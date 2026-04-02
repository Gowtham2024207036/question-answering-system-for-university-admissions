import numpy as np
from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer
import json
from pathlib import Path
import logging
from tqdm import tqdm
import re

logger = logging.getLogger(__name__)

class SimpleBM25:
    """A simple BM25 implementation that works without external dependencies"""
    
    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_lengths = np.array([len(doc) for doc in corpus])
        self.avg_doc_length = np.mean(self.doc_lengths) if len(corpus) > 0 else 0
        self.doc_count = len(corpus)
        self.doc_freqs = self._compute_doc_frequencies()
        self.idf = self._compute_idf()
    
    def _compute_doc_frequencies(self) -> Dict[str, int]:
        """Compute document frequencies for each term"""
        doc_freqs = {}
        for doc in self.corpus:
            for term in set(doc):
                doc_freqs[term] = doc_freqs.get(term, 0) + 1
        return doc_freqs
    
    def _compute_idf(self) -> Dict[str, float]:
        """Compute inverse document frequency for each term"""
        idf = {}
        for term, freq in self.doc_freqs.items():
            idf[term] = np.log((self.doc_count - freq + 0.5) / (freq + 0.5) + 1)
        return idf
    
    def get_scores(self, query: List[str]) -> np.ndarray:
        """Compute BM25 scores for all documents"""
        if self.doc_count == 0:
            return np.array([])
            
        scores = np.zeros(self.doc_count)
        query_term_freq = {}
        for term in query:
            query_term_freq[term] = query_term_freq.get(term, 0) + 1
        
        for i, doc in enumerate(self.corpus):
            doc_term_freq = {}
            for term in doc:
                doc_term_freq[term] = doc_term_freq.get(term, 0) + 1
                
            doc_score = 0
            
            for term in set(query):
                if term in self.idf:
                    term_freq = doc_term_freq.get(term, 0)
                    # BM25 formula
                    numerator = term_freq * (self.k1 + 1)
                    denominator = term_freq + self.k1 * (1 - self.b + self.b * self.doc_lengths[i] / self.avg_doc_length)
                    if denominator > 0:
                        doc_score += self.idf[term] * (numerator / denominator)
            
            scores[i] = doc_score
        
        return scores

class HybridRetrieval:
    def __init__(self, workspace_path: str):
        self.workspace = Path(workspace_path)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize both retrieval systems
        self.chroma_client = None
        self.chroma_collection = None
        self.bm25_index = None
        self.chunks = []
        self.chunk_texts = []
        
    def initialize_hybrid_system(self):
        """Initialize both ChromaDB and BM25 systems"""
        logger.info("🚀 Initializing Hybrid Retrieval System...")
        
        # Load your existing chunks
        if not self.load_chunks():
            return False
        
        # Initialize ChromaDB (using your existing setup)
        if not self.initialize_chroma():
            return False
        
        # Initialize BM25  
        if not self.initialize_bm25():
            return False
            
        logger.info("✅ Hybrid retrieval system ready!")
        logger.info(f"   • ChromaDB: {self.chroma_collection.count()} vectors")
        logger.info(f"   • BM25: {len(self.chunk_texts)} documents")
        return True
    
    def load_chunks(self):
        """Load your existing chunks"""
        chunks_file = self.workspace / "chunks.jsonl"
        if not chunks_file.exists():
            logger.error("❌ chunks.jsonl not found")
            return False
        
        self.chunks = []
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))
        
        self.chunk_texts = [chunk['text'] for chunk in self.chunks]
        logger.info(f"📚 Loaded {len(self.chunks)} chunks")
        return True
    
    def initialize_chroma(self):
        """Initialize ChromaDB semantic search"""
        try:
            chroma_path = self.workspace / "chroma_db"
            self.chroma_client = chromadb.PersistentClient(path=str(chroma_path))
            
            # Get the collection you created in embed_index_fixed.py
            self.chroma_collection = self.chroma_client.get_collection("document_chunks")
            logger.info(f"✅ ChromaDB initialized with {self.chroma_collection.count()} vectors")
            return True
            
        except Exception as e:
            logger.error(f"❌ ChromaDB initialization failed: {e}")
            return False
    
    def initialize_bm25(self):
        """Initialize BM25 keyword search with fallback"""
        try:
            logger.info("🔤 Building BM25 index...")
            
            # Tokenize documents
            tokenized_corpus = [self.tokenize(text) for text in self.chunk_texts]
            
            # Try to use optimized BM25, fallback to simple version
            try:
                from rank_bm25 import BM25Okapi
                logger.info("   Using optimized rank-bm25")
                self.bm25_index = BM25Okapi(tokenized_corpus)
            except ImportError:
                logger.info("   Using built-in SimpleBM25 (install 'rank-bm25' for better performance)")
                self.bm25_index = SimpleBM25(tokenized_corpus)
            
            logger.info("✅ BM25 initialized")
            return True
            
        except Exception as e:
            logger.error(f"❌ BM25 initialization failed: {e}")
            return False
    
    def tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for BM25"""
        if not text:
            return []
            
        # Enhanced tokenization for TNEA context
        text = text.lower()
        # Split and clean tokens
        tokens = re.findall(r'\b\w+\b', text)  # Better tokenization
        # Remove very short tokens except important acronyms
        tokens = [t for t in tokens if len(t) > 2 or t in ['bc', 'sc', 'st', 'oc', 'mbc', 'cse', 'ai', 'it']]
        return tokens
    
    def hybrid_search(self, query: str, user_context: Dict = None, k: int = 10) -> List[Dict]:
        """Perform hybrid search combining ChromaDB and BM25"""
        
        # Get results from both systems
        chroma_results = self.chroma_search(query, k * 3)
        bm25_results = self.bm25_search(query, k * 3)
        
        # Combine and re-rank
        combined_results = self.combine_and_rerank(
            query, chroma_results, bm25_results, user_context, k
        )
        
        return combined_results
    
    def chroma_search(self, query: str, k: int) -> List[Dict]:
        """Semantic search with ChromaDB"""
        try:
            # Search ChromaDB
            results = self.chroma_collection.query(
                query_texts=[query],
                n_results=min(k, self.chroma_collection.count()),
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results to match your existing structure
            formatted_results = []
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                # Convert distance to similarity score (ChromaDB uses distance)
                similarity = 1 - distance
                
                formatted_results.append({
                    'text': doc,
                    'metadata': metadata,
                    'score': similarity,
                    'type': 'semantic',
                    'similarity': similarity,
                    'keyword_score': 0  # Will be filled in combination
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"⚠️ ChromaDB search error: {e}")
            return []
    
    def bm25_search(self, query: str, k: int) -> List[Dict]:
        """Keyword search with BM25"""
        try:
            # Tokenize query
            tokenized_query = self.tokenize(query)
            
            if not tokenized_query or not self.bm25_index:
                return []
            
            # Get scores
            scores = self.bm25_index.get_scores(tokenized_query)
            
            # Get top k results
            top_indices = np.argsort(scores)[::-1][:k]
            
            # Format results
            results = []
            for idx in top_indices:
                if scores[idx] > 0 and idx < len(self.chunks):  # Only include relevant results
                    # Find the corresponding chunk
                    chunk = self.chunks[idx]
                    
                    results.append({
                        'text': chunk['text'],
                        'metadata': {
                            'doc_id': chunk.get('doc_id', ''),
                            'chunk_id': chunk.get('chunk_id', ''),
                            'pages': chunk.get('pages', [])
                        },
                        'score': float(scores[idx]),
                        'type': 'keyword',
                        'similarity': 0,  # Will be filled in combination
                        'keyword_score': float(scores[idx])
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"⚠️ BM25 search error: {e}")
            return []
    
    def combine_and_rerank(self, query: str, chroma_results: List[Dict], 
                          bm25_results: List[Dict], user_context: Dict, k: int) -> List[Dict]:
        """Combine and re-rank results from both systems"""
        
        # Create unified results dictionary
        all_results = {}
        
        # Add ChromaDB results
        for result in chroma_results:
            chunk_id = result['metadata'].get('chunk_id', f"chroma_{id(result)}")
            all_results[chunk_id] = {
                **result,
                'semantic_score': result['score'],
                'keyword_score': 0,
                'combined_score': result['score']  # Start with semantic score
            }
        
        # Add BM25 results and combine scores
        for result in bm25_results:
            chunk_id = result['metadata'].get('chunk_id', f"bm25_{id(result)}")
            keyword_score = result['score']
            
            if chunk_id in all_results:
                # Already exists - update keyword score and recombine
                all_results[chunk_id]['keyword_score'] = keyword_score
                all_results[chunk_id]['combined_score'] = self.compute_combined_score(
                    all_results[chunk_id]['semantic_score'], 
                    keyword_score
                )
            else:
                # New result - add with semantic score 0
                all_results[chunk_id] = {
                    **result,
                    'semantic_score': 0,
                    'keyword_score': keyword_score,
                    'combined_score': keyword_score  # Start with keyword score
                }
        
        # Convert to list and apply context boosting
        results_list = list(all_results.values())
        
        # Apply user context boosting
        if user_context:
            results_list = self.apply_context_boosting(results_list, user_context, query)
        
        # Sort by combined score
        results_list.sort(key=lambda x: x['combined_score'], reverse=True)
        
        # Return top k
        return results_list[:k]
    
    def compute_combined_score(self, semantic_score: float, keyword_score: float) -> float:
        """Compute hybrid score combining semantic and keyword matches"""
        # Normalize scores to similar ranges
        norm_semantic = semantic_score  # ChromaDB similarity already 0-1
        norm_keyword = min(keyword_score / 10.0, 1.0)  # BM25 scores can be large
        
        # Weighted combination - tuned for TNEA queries
        semantic_weight = 0.6  # Semantic understanding is generally better
        keyword_weight = 0.4   # But exact matches are important for documents/certificates
        
        combined = (semantic_weight * norm_semantic) + (keyword_weight * norm_keyword)
        return combined
    
    def apply_context_boosting(self, results: List[Dict], user_context: Dict, query: str) -> List[Dict]:
        """Boost results based on user context"""
        boosted_results = []
        
        for result in results:
            boosted_score = result['combined_score']
            text = result['text'].lower()
            query_lower = query.lower()
            
            # Boost category-specific content
            if user_context.get('category'):
                category = user_context['category'].lower()
                category_terms = [category, f"{category} category", f"for {category}"]
                
                if any(term in text for term in category_terms):
                    boosted_score *= 1.3
                    result['context_boost'] = 'category_match'
            
            # Boost cutoff-related content for marks queries
            if user_context.get('cutoff_score') and any(term in query_lower for term in ['cutoff', 'marks', 'score']):
                if any(term in text for term in ['cutoff', 'minimum marks', 'score']):
                    boosted_score *= 1.2
                    result['context_boost'] = 'cutoff_relevant'
            
            # Boost branch-specific content
            if user_context.get('preferred_branches'):
                for branch in user_context['preferred_branches']:
                    branch_lower = branch.lower()
                    if branch_lower in text and any(term in query_lower for term in ['branch', 'course', 'department']):
                        boosted_score *= 1.25
                        result['context_boost'] = 'branch_match'
            
            # Boost document-related content for document queries
            if any(term in query_lower for term in ['document', 'certificate', 'required']):
                if any(term in text for term in ['document', 'certificate', 'required', 'submit']):
                    boosted_score *= 1.15
                    result['context_boost'] = 'document_relevant'
            
            result['boosted_score'] = boosted_score
            boosted_results.append(result)
        
        # Re-sort by boosted score
        boosted_results.sort(key=lambda x: x['boosted_score'], reverse=True)
        return boosted_results