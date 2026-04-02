# test_chroma.py
import chromadb
from pathlib import Path

def test_chroma(workspace_path: str):
    workspace = Path(workspace_path)
    chroma_path = workspace / "chroma_db"
    
    try:
        client = chromadb.PersistentClient(path=str(chroma_path))
        collection = client.get_collection("document_chunks")
        count = collection.count()
        print(f"✅ ChromaDB working! Collection has {count} documents")
        
        # Test a simple query
        results = collection.query(
            query_texts=["What documents are required?"],
            n_results=3
        )
        print(f"✅ Query test successful! Found {len(results['documents'][0])} results")
        return True
        
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")
        return False

if __name__ == "__main__":
    test_chroma("workspace")