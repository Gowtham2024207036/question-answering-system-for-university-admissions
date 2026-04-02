import chromadb
from pathlib import Path
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fix_chromadb(workspace: str):
    """Fix ChromaDB issues"""
    workspace_path = Path(workspace)
    chroma_path = workspace_path / "chroma_db"
    
    print("🔧 Fixing ChromaDB...")
    
    try:
        # Clear existing ChromaDB (if corrupted)
        import shutil
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
            print("🗑️  Cleared existing ChromaDB")
        
        # Recreate ChromaDB
        client = chromadb.PersistentClient(path=str(chroma_path))
        
        # Create collection with proper configuration
        collection = client.create_collection(
            name="document_chunks",
            metadata={"description": "TNEA document chunks"},
            embedding_function=None  # We'll provide our own embeddings
        )
        
        print("✅ ChromaDB fixed and ready!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to fix ChromaDB: {e}")
        return False

def check_chunks_file(workspace: str):
    """Check if chunks file is valid"""
    chunks_file = Path(workspace) / "chunks.jsonl"
    
    if not chunks_file.exists():
        print("❌ chunks.jsonl not found")
        return False
    
    # Count valid chunks
    valid_chunks = 0
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                chunk = json.loads(line.strip())
                if chunk.get('text', '').strip():
                    valid_chunks += 1
            except json.JSONDecodeError:
                print(f"⚠️  Invalid JSON at line {line_num}")
                continue
    
    print(f"📊 Found {valid_chunks} valid chunks in chunks.jsonl")
    return valid_chunks > 0

def recreate_embeddings(workspace: str):
    """Recreate embeddings with proper error handling"""
    try:
        from embed_index import VectorStorage, load_chunks
        
        print("🔄 Recreating embeddings...")
        
        # Load chunks
        chunks_file = Path(workspace) / "chunks.jsonl"
        chunks = load_chunks(str(chunks_file))
        
        if not chunks:
            print("❌ No valid chunks found")
            return False
        
        # Initialize storage
        storage = VectorStorage(workspace)
        
        # Load model with smaller batch size
        storage.load_embedding_model("all-MiniLM-L6-v2")  # Smaller model
        
        # Generate embeddings with small batches
        texts = [chunk['text'] for chunk in chunks]
        embeddings = storage.generate_embeddings(texts, batch_size=32)
        
        # Initialize storage with embedding dimension
        storage.initialize_storage(embeddings.shape[1])
        
        # Store data with very small batches
        storage.store_data(chunks, embeddings, embeddings.shape[1])
        
        print("✅ Embeddings recreated successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to recreate embeddings: {e}")
        return False

if __name__ == "__main__":
    workspace = "./workspace"
    
    print("🚀 ChromaDB Fixing Process...")
    
    # Step 1: Check chunks
    if not check_chunks_file(workspace):
        print("Please run chunking process first!")
        exit(1)
    
    # Step 2: Fix ChromaDB
    if not fix_chromadb(workspace):
        exit(1)
    
    # Step 3: Recreate embeddings
    if not recreate_embeddings(workspace):
        exit(1)
    
    # Step 4: Verify
    try:
        client = chromadb.PersistentClient(path=str(Path(workspace) / "chroma_db"))
        collection = client.get_collection("document_chunks")
        count = collection.count()
        print(f"🎉 SUCCESS! ChromaDB now has {count} documents!")
    except Exception as e:
        print(f"❌ Verification failed: {e}")