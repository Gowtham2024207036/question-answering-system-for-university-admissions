# embed_index.py
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from tqdm import tqdm
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VectorStorage:
    def __init__(self, workspace: str, vector_db: str = "chroma"):
        self.workspace = Path(workspace)
        self.vector_db = vector_db
        self.collection = None
        self.client = None
        self.embedding_model = None
        
        # Create workspace directory
        self.workspace.mkdir(parents=True, exist_ok=True)
        
    def initialize_storage(self, embedding_dim: int = None):
        """Initialize vector database with batching support"""
        try:
            if self.vector_db == "chroma":
                self._initialize_chroma(embedding_dim)
            else:
                raise ValueError(f"Unsupported vector database: {self.vector_db}")
            logger.info("✅ Vector storage initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize vector storage: {e}")
            raise
    
    def _initialize_chroma(self, embedding_dim: int):
        """Initialize ChromaDB with persistent storage"""
        chroma_path = self.workspace / "chroma_db"
        self.client = chromadb.PersistentClient(path=str(chroma_path))
        
        # Create or get collection
        collection_name = "document_chunks"
        try:
            self.collection = self.client.get_collection(collection_name)
            logger.info(f"📁 Using existing collection: {collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Document chunks for QA system"}
            )
            logger.info(f"📁 Created new collection: {collection_name}")
    
    def load_embedding_model(self, model_name: str = None):
        """Load sentence transformer model with language detection"""
        if model_name:
            logger.info(f"Loading specified model: {model_name}")
            self.embedding_model = SentenceTransformer(model_name)
        else:
            # Auto-select model based on content (you can modify this logic)
            default_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            logger.info(f"Auto-selected model: {default_model}")
            self.embedding_model = SentenceTransformer(default_model)
        
        logger.info(f"✅ Loaded embedding model: {self.embedding_model.get_sentence_embedding_dimension()}D")
        return self.embedding_model
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        """Generate embeddings with batching to avoid memory issues"""
        if not self.embedding_model:
            raise ValueError("Embedding model not loaded")
        
        logger.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Batches"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            all_embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(all_embeddings)
        logger.info(f"✅ Generated embeddings shape: {embeddings.shape}")
        return embeddings
    
    def store_data(self, chunks: List[Dict], embeddings: np.ndarray, embedding_dim: int):
        """Store chunks and embeddings with proper batching"""
        if self.vector_db == "chroma":
            self._store_chroma_batched(chunks, embeddings, batch_size=4000)  # Safe batch size
        else:
            raise ValueError(f"Unsupported vector database: {self.vector_db}")
    
    def _store_chroma_batched(self, chunks: List[Dict], embeddings: np.ndarray, batch_size: int = 4000):
        """Store data in ChromaDB with batching to avoid size limits"""
        logger.info(f"Storing {len(chunks)} chunks in batches of {batch_size}")
        
        # Prepare data
        documents = []
        metadatas = []
        ids = []
        
        for i, chunk in enumerate(chunks):
            documents.append(chunk['text'])
            metadatas.append({
                'doc_id': chunk.get('doc_id', ''),
                'chunk_id': chunk.get('chunk_id', ''),
                'pages': str(chunk.get('pages', [])),
                'source': chunk.get('source', '')
            })
            ids.append(f"chunk_{i}")
        
        # Store in batches
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Storing batches"):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(documents))
            
            batch_documents = documents[start_idx:end_idx]
            batch_metadatas = metadatas[start_idx:end_idx]
            batch_ids = ids[start_idx:end_idx]
            batch_embeddings = embeddings[start_idx:end_idx].tolist()
            
            try:
                self.collection.add(
                    documents=batch_documents,
                    metadatas=batch_metadatas,
                    ids=batch_ids,
                    embeddings=batch_embeddings
                )
                logger.info(f"✅ Stored batch {batch_idx + 1}/{total_batches} ({len(batch_documents)} chunks)")
            except Exception as e:
                logger.error(f"❌ Failed to store batch {batch_idx + 1}: {e}")
                # Try with smaller batch size
                if "batch size" in str(e).lower():
                    logger.info("Retrying with smaller batch size...")
                    self._store_chroma_small_batches(
                        batch_documents, batch_metadatas, batch_ids, batch_embeddings, 
                        min_batch_size=1000
                    )
    
    def _store_chroma_small_batches(self, documents, metadatas, ids, embeddings, min_batch_size=1000):
        """Store data with progressively smaller batch sizes"""
        current_batch_size = len(documents)
        
        while current_batch_size >= min_batch_size:
            try:
                # Split into smaller batches
                sub_batch_size = current_batch_size // 2
                if sub_batch_size < min_batch_size:
                    sub_batch_size = min_batch_size
                
                for i in range(0, len(documents), sub_batch_size):
                    end_idx = min(i + sub_batch_size, len(documents))
                    
                    self.collection.add(
                        documents=documents[i:end_idx],
                        metadatas=metadatas[i:end_idx],
                        ids=ids[i:end_idx],
                        embeddings=embeddings[i:end_idx]
                    )
                    logger.info(f"✅ Stored sub-batch ({end_idx - i} chunks)")
                
                break  # Success
                
            except Exception as e:
                if "batch size" in str(e).lower() and current_batch_size > min_batch_size:
                    current_batch_size = current_batch_size // 2
                    logger.info(f"Reducing batch size to {current_batch_size}")
                else:
                    logger.error(f"❌ Failed to store even with small batches: {e}")
                    break

def load_chunks(chunks_file: str) -> List[Dict]:
    """Load and validate chunks from JSONL file"""
    chunks = []
    valid_chunks = 0
    
    try:
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    chunk = json.loads(line)
                    # Validate required fields
                    if 'text' in chunk and chunk['text'].strip():
                        # Ensure all chunks have required fields
                        chunk.setdefault('doc_id', f'doc_{line_num}')
                        chunk.setdefault('chunk_id', f'chunk_{line_num}')
                        chunk.setdefault('pages', [])
                        chunk.setdefault('source', 'unknown')
                        
                        chunks.append(chunk)
                        valid_chunks += 1
                    else:
                        logger.warning(f"Skipping invalid chunk at line {line_num}: missing text")
                        
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON at line {line_num}: {e}")
        
        logger.info(f"✅ Loaded {valid_chunks} valid chunks from {chunks_file}")
        return chunks
        
    except Exception as e:
        logger.error(f"❌ Failed to load chunks from {chunks_file}: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Embed and index document chunks")
    parser.add_argument("--chunks", required=True, help="Path to chunks.jsonl file")
    parser.add_argument("--workspace", required=True, help="Workspace directory for storage")
    parser.add_argument("--vector_db", default="chroma", choices=["chroma"], help="Vector database to use")
    parser.add_argument("--model", help="Specific embedding model to use")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for embedding generation")
    
    args = parser.parse_args()
    
    try:
        # Load chunks
        chunks = load_chunks(args.chunks)
        if not chunks:
            logger.error("❌ No valid chunks found")
            return
        
        # Initialize storage
        storage = VectorStorage(args.workspace, args.vector_db)
        
        # Load embedding model
        storage.load_embedding_model(args.model)
        
        # Generate embeddings
        texts = [chunk['text'] for chunk in chunks]
        embeddings = storage.generate_embeddings(texts, batch_size=args.batch_size)
        
        # Initialize storage with embedding dimension
        storage.initialize_storage(embeddings.shape[1])
        
        # Store data with batching
        storage.store_data(chunks, embeddings, embeddings.shape[1])
        
        logger.info("🎉 Embedding and indexing completed successfully!")
        
        # Print summary
        logger.info(f"📊 Summary:")
        logger.info(f"   • Chunks processed: {len(chunks)}")
        logger.info(f"   • Embedding dimension: {embeddings.shape[1]}")
        logger.info(f"   • Vector database: {args.vector_db}")
        logger.info(f"   • Storage location: {args.workspace}")
        
    except Exception as e:
        logger.error(f"❌ Embedding and indexing failed: {e}")
        raise

if __name__ == "__main__":
    main()