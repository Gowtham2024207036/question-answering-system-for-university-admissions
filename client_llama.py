import os, json, argparse, hashlib, time, requests
from pathlib import Path
from datetime import datetime
import logging
import re
from typing import List, Dict, Any, Optional

# Import the new hybrid system
from hybrid_client import HybridTNEAClient

try:
    from postprocess import PostProcessor
    HAVE_POSTPROCESSING = True
except ImportError:
    HAVE_POSTPROCESSING = False
    print("Post-processing module not available")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure for your LM Studio setup
LM_HOST = os.getenv("LM_HOST", "http://127.0.0.1:1234")
LM_MODEL = os.getenv("LM_MODEL", "openai/gpt-oss-20b")
TIMEOUT = 120

class EnhancedTNEAClient:
    def __init__(self, workspace: str):
        self.workspace = Path(workspace)
        
        # Initialize the hybrid system
        self.hybrid_client = HybridTNEAClient(workspace)
        
        # Conversation tracking
        self.conversation_history = {}
        
        logger.info("✅ Enhanced TNEA Client initialized with hybrid retrieval")

    def initialize_system(self):
        """Initialize the complete system"""
        try:
            # The hybrid client already initializes everything
            logger.info("🚀 System initialization complete!")
            return True
        except Exception as e:
            logger.error(f"❌ System initialization failed: {e}")
            return False

    def process_query(self, user_id: str, query: str, use_hybrid: bool = True) -> Dict[str, Any]:
        try:
            if use_hybrid:
                response = self.hybrid_client.process_message(user_id, query)
                
                if response['retrieved_count'] > 0:
                    llm_response = self.call_llm_with_hybrid_context(query, response)
                    response['llm_answer'] = llm_response
                    response['answer'] = llm_response  # Replace the placeholder
                else:
                    llm_response = self.call_llama_lm_studio_simple(query)
                    response['llm_answer'] = llm_response
                    response['answer'] = llm_response
                
                # Store conversation
                self._store_conversation(user_id, query, response)
                
                return response
            else:
                return self._fallback_processing(user_id, query)
                
        except Exception as e:
            logger.error(f"❌ Error processing query: {e}")
            return self._error_response(user_id, query, str(e))

    def call_llm_with_hybrid_context(self, query: str, hybrid_response: Dict[str, Any]) -> str:
        try:
            prompt = self._build_llama_prompt_with_hybrid_context(query, hybrid_response)
            
            llm_result = self.call_llama_lm_studio(prompt)
            
            return llm_result.get('text', 'I apologize, but I encountered an error generating the response.')
            
        except Exception as e:
            logger.error(f"❌ LLM call failed: {e}")
            return self._generate_fallback_response(hybrid_response)

    def _build_llama_prompt_with_hybrid_context(self, query: str, hybrid_response: Dict[str, Any]) -> str:
        
        user_profile = hybrid_response.get('user_profile', 'No specific context')
        retrieval_analysis = hybrid_response.get('retrieval_analysis', {})
        
        # Build documents context
        docs_section = ""
        if hybrid_response.get('retrieved_docs'):
            docs_section = "RETRIEVED DOCUMENTS (most relevant first):\n"
            for i, doc in enumerate(hybrid_response['retrieved_docs'][:6]):  # Top 6 docs
                source = doc['metadata'].get('doc_id', 'Unknown')
                score = doc.get('combined_score', 0)
                boost = f" [Context Boost: {doc.get('context_boost', 'none')}]" if doc.get('context_boost') else ""
                
                docs_section += f"\n📄 Document {i+1} [Source: {source}, Relevance: {score:.3f}{boost}]:\n"
                docs_section += f"{doc['text'][:600]}...\n"
        
        # Build retrieval analysis
        analysis_section = ""
        if retrieval_analysis.get('total_results', 0) > 0:
            analysis_section = f"""
RETRIEVAL ANALYSIS:
• Found {retrieval_analysis['total_results']} relevant documents
• {retrieval_analysis.get('semantic_strong', 0)} strong semantic matches
• {retrieval_analysis.get('keyword_strong', 0)} strong keyword matches
• {retrieval_analysis.get('context_boosted', 0)} documents boosted by user context
"""
        
        prompt = f"""<|start_header_id|>system<|end_header_id|>

You are an expert TNEA (Tamil Nadu Engineering Admissions) counselor. Provide accurate, personalized advice based on the retrieved documents and student context.

STUDENT CONTEXT:
{user_profile}

{analysis_section}

{docs_section}

USER QUESTION: {query}

CRITICAL GUIDELINES:
1. Base your answer PRIMARILY on the provided documents
2. Cite specific information from the documents using format: [Document X]
3. Consider the student's category, marks, and preferences when relevant
4. Provide actionable, specific advice
5. If information conflicts, prioritize official documents
6. Be realistic about admission chances based on cutoff scores
7. For lists (required documents, procedures), use bullet points with citations
8. If information is incomplete, mention what additional details would help

<|eot_id|>
<|start_header_id|>user<|end_header_id|>

Question: {query}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

Based on the provided documents""" + (" and your specific context," if "context" in user_profile.lower() else ",")

        return prompt

    def call_llama_lm_studio(self, prompt: str, model: str = LM_MODEL, host: str = LM_HOST, 
                            timeout: int = TIMEOUT, max_tokens=1024, temperature=0.1):
        url = host.rstrip("/") + "/v1/chat/completions"
        
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "stream": False,
            "stop": ["<|eot_id|>", "<|end_of_text|>"]
        }
        
        try:
            logger.info(f"🤖 Calling LM Studio at {host}...")
            start_time = time.time()
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            response_time = time.time() - start_time
            
            # Extract content
            if "choices" in data and len(data["choices"]) > 0:
                content = data["choices"][0].get("message", {}).get("content", "")
            else:
                content = data.get("choices", [{}])[0].get("text", "")
            
            # Log usage
            usage = data.get("usage", {})
            logger.info(f"✅ LLM Response received in {response_time:.2f}s")
            if usage:
                logger.info(f"   Tokens: {usage.get('prompt_tokens', 0)} prompt, {usage.get('completion_tokens', 0)} completion")
            
            return {
                "raw": data,
                "text": content.strip(),
                "model": model,
                "tokens": usage,
                "response_time": response_time
            }
            
        except requests.exceptions.ConnectionError:
            error_msg = f"❌ Cannot connect to LM Studio at {host}. Please ensure LM Studio is running."
            logger.error(error_msg)
            return {"text": error_msg, "model": model, "error": "Connection failed"}
        except requests.exceptions.Timeout:
            error_msg = f"❌ Request timeout after {timeout} seconds. LM Studio might be busy."
            logger.error(error_msg)
            return {"text": error_msg, "model": model, "error": "Timeout"}
        except Exception as e:
            error_msg = f"❌ LLM API Error: {e}"
            logger.error(error_msg)
            return {"text": "I apologize, but I'm having trouble accessing the AI service right now. Please check if LM Studio is running.", "model": model, "error": str(e)}

    def call_llama_lm_studio_simple(self, query: str) -> str:
        prompt = f"""<|start_header_id|>system<|end_header_id|>

You are a TNEA (Tamil Nadu Engineering Admissions) expert. Provide helpful information about engineering admissions in Tamil Nadu.

<|eot_id|>
<|start_header_id|>user<|end_header_id|>

Question: {query}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""
        
        result = self.call_llama_lm_studio(prompt)
        return result.get('text', 'I apologize, but I encountered an error.')

    def _generate_fallback_response(self, hybrid_response: Dict[str, Any]) -> str:
        """Generate fallback response when LLM fails"""
        retrieved_count = hybrid_response.get('retrieved_count', 0)
        user_context = hybrid_response.get('user_context_used', False)
        
        if retrieved_count > 0:
            return f"I found {retrieved_count} relevant documents about your query. However, I'm currently unable to process them fully. Please try again in a moment."
        else:
            return "I'm currently unable to access my knowledge base. Please try again shortly or rephrase your question."

    def _store_conversation(self, user_id: str, query: str, response: Dict[str, Any]):
        """Store conversation history"""
        if user_id not in self.conversation_history:
            self.conversation_history[user_id] = []
        
        self.conversation_history[user_id].append({
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'response': response,
            'retrieved_count': response.get('retrieved_count', 0),
            'user_context_used': response.get('user_context_used', False)
        })
        
        # Keep only last 20 conversations per user
        if len(self.conversation_history[user_id]) > 20:
            self.conversation_history[user_id] = self.conversation_history[user_id][-20:]

    def _fallback_processing(self, user_id: str, query: str) -> Dict[str, Any]:
        """Fallback processing using original methods"""
        logger.warning("Using fallback processing")
        
        # This would use your original retrieve_with_embeddings or retrieve_with_keywords
        # For now, just call LLM directly
        llm_response = self.call_llama_lm_studio_simple(query)
        
        return {
            'answer': llm_response,
            'retrieved_count': 0,
            'user_context_used': False,
            'retrieval_analysis': {'total_results': 0, 'method_breakdown': 'Fallback mode'},
            'user_profile': 'Unknown (fallback mode)'
        }

    def _error_response(self, user_id: str, query: str, error: str) -> Dict[str, Any]:
        """Generate error response"""
        logger.error(f"Error for user {user_id}: {error}")
        
        return {
            'answer': f"I apologize, but I encountered an error processing your query: {error}. Please try again.",
            'retrieved_count': 0,
            'user_context_used': False,
            'retrieval_analysis': {'total_results': 0, 'method_breakdown': 'Error'},
            'user_profile': 'Unknown',
            'error': error
        }

    def get_conversation_history(self, user_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a user"""
        return self.conversation_history.get(user_id, [])

    def debug_workspace(self):
        """Debug the workspace structure"""
        print("\n🔍 WORKSPACE DEBUG INFO:")
        print(f"Workspace path: {self.workspace}")
        
        # Check chunks file
        chunks_file = self.workspace / "chunks.jsonl"
        if chunks_file.exists():
            chunk_count = sum(1 for _ in open(chunks_file, 'r', encoding='utf-8'))
            print(f"✅ chunks.jsonl: {chunk_count} chunks")
        else:
            print("❌ chunks.jsonl: NOT FOUND")  
        
        # Check ChromaDB
        chroma_path = self.workspace / "chroma_db"
        if chroma_path.exists():
            print(f"✅ chroma_db: EXISTS")
            try:
                import chromadb
                client = chromadb.PersistentClient(path=str(chroma_path))
                collection = client.get_collection("document_chunks")
                count = collection.count()
                print(f"   Documents in ChromaDB: {count}")
            except Exception as e:
                print(f"   ChromaDB access error: {e}")
        else:
            print("❌ chroma_db: NOT FOUND")
        
        # Check user contexts
        user_contexts_file = self.workspace / "user_contexts.json"
        if user_contexts_file.exists():
            with open(user_contexts_file, 'r') as f:
                contexts = json.load(f)
            print(f"✅ user_contexts.json: {len(contexts)} users")
        else:
            print("❌ user_contexts.json: NOT FOUND")
        
        print()

def print_welcome_message():
    """Print welcome message with usage tips"""
    print("\n" + "="*70)
    print("🎓 TNEA ENGINEERING ADMISSIONS ASSISTANT")
    print("="*70)
    print("Powered by Hybrid Retrieval (ChromaDB + BM25) + User Context + Llama 3.1")
    print("="*70)
    print("💡 RECOMMENDED QUESTIONS:")
    print("   Required Documents:")
    print("   - 'What certificates are required for counseling?'")
    print("   - 'Documents needed for TNEA admission'")
    print("   - 'What to bring for certificate verification?'")
    print()
    print("   Dates & Schedules:")
    print("   - 'TNEA 2025 important dates'")
    print("   - 'Counseling schedule for engineering'")
    print("   - 'When does online registration start?'")
    print()
    print("   Reservations & Eligibility:")
    print("   - '7.5% government school reservation'")
    print("   - 'Eligibility criteria for engineering'")
    print("   - 'Special reservation categories'")
    print()
    print("   Personalized Advice:")
    print("   - 'I have 95 maths, 90 physics, 85 chemistry, BC category'")
    print("   - 'What are my chances for Computer Science?'")
    print("   - 'Which colleges accept 180 cutoff for BC?'")
    print("="*70)
    print("Type 'quit' to exit | Uses hybrid semantic + keyword search")
    print("="*70)

def postprocess_and_save(workspace: Path, user_id: str, query: str, response: dict):
    """
    Enhanced saving with post-processing for structured output
    """
    try:
        outdir = workspace / "llm_responses"
        outdir.mkdir(parents=True, exist_ok=True)
        
        safe_query = hashlib.md5(query.encode()).hexdigest()[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"llama_{timestamp}_{user_id}_{safe_query}.json"
        
        output_data = {
            "user_id": user_id,
            "query": query,
            "response": response,
            "metadata": {
                "retrieved_count": response.get('retrieved_count', 0),
                "user_context_used": response.get('user_context_used', False),
                "user_profile": response.get('user_profile', 'Unknown'),
                "saved_at": datetime.utcnow().isoformat() + "Z",
                "model_family": "llama-3.1-8b-instruct"
            }
        }
        
        output_path = outdir / fname
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        # Post-processing if available
        if HAVE_POSTPROCESSING:
            try:
                processor = PostProcessor(workspace)
                structured_output, structured_path = processor.postprocess_llm_response(output_path)
                if structured_output:
                    logger.info(f"✅ Post-processing complete: {structured_path}")
                    return structured_path
            except Exception as e:
                logger.warning(f"Post-processing failed: {e}")
        
        return str(output_path)
        
    except Exception as e:
        logger.error(f"Error saving response: {e}")
        return None

def main():
    ap = argparse.ArgumentParser(description="Enhanced Llama Client with Hybrid Retrieval")
    ap.add_argument("--workspace", required=True, help="Workspace directory")
    ap.add_argument("--query", help="Single question to ask")
    ap.add_argument("--user_id", default="default_user", help="User ID for context tracking")
    ap.add_argument("--k", type=int, default=8, help="Number of documents to retrieve")
    ap.add_argument("--model", default=LM_MODEL, help="LLM model to use")
    ap.add_argument("--interactive", action="store_true", help="Interactive mode")
    ap.add_argument("--debug", action="store_true", help="Debug mode")
    ap.add_argument("--no_hybrid", action="store_true", help="Disable hybrid retrieval")
    ap.add_argument("--max_tokens", type=int, default=1024, help="Max tokens for LLM")
    
    args = ap.parse_args()
    
    # Initialize client
    client = EnhancedTNEAClient(args.workspace)
    
    if not client.initialize_system():
        logger.error("❌ Failed to initialize system")
        return
    
    # Show debug info
    if args.debug:
        client.debug_workspace()
    
    if args.interactive:
        print_welcome_message()
        
        while True:
            try:
                query = input("\n❓ Question: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Thank you for using TNEA Assistant!")
                    break
                if not query:
                    continue
                
                # Process query
                start_time = time.time()
                response = client.process_query(
                    args.user_id, 
                    query, 
                    use_hybrid=not args.no_hybrid
                )
                processing_time = time.time() - start_time
                
                # Display response
                print("\n" + "="*60)
                print("💡 ANSWER:")
                print("="*60)
                print(response['answer'])
                print("="*60)
                
                # Show retrieval info
                retrieval_info = response.get('retrieval_analysis', {})
                if retrieval_info.get('total_results', 0) > 0:
                    print(f"\n📊 Retrieval: {retrieval_info['total_results']} docs | "
                          f"Semantic: {retrieval_info.get('semantic_strong', 0)} | "
                          f"Keyword: {retrieval_info.get('keyword_strong', 0)} | "
                          f"Context: {retrieval_info.get('context_boosted', 0)}")
                
                if response.get('user_context_used'):
                    print(f"👤 User Context: {response.get('user_profile', 'Active')}")
                
                print(f"⏱️  Processing time: {processing_time:.2f}s")
                
                # Save response
                saved_path = postprocess_and_save(
                    Path(args.workspace), args.user_id, query, response
                )
                if saved_path:
                    print(f"💾 Response saved to: {saved_path}")
                
            except KeyboardInterrupt:
                print("\n👋 Exiting...")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                logger.exception("Interactive session error")
        
        return
    
    # Single query mode
    if args.query:
        start_time = time.time()
        response = client.process_query(
            args.user_id, 
            args.query, 
            use_hybrid=not args.no_hybrid
        )
        processing_time = time.time() - start_time
        
        # Save response
        saved_path = postprocess_and_save(
            Path(args.workspace), args.user_id, args.query, response
        )
        
        print(f"\n✅ Response received in {processing_time:.2f}s!")
        print(f"📝 Query: {args.query}")
        print(f"👤 User: {args.user_id}")
        print(f"🤖 Model: {args.model}")
        if saved_path:
            print(f"💾 Saved to: {saved_path}")
        
        print("\n" + "="*50)
        print("💡 ANSWER:")
        print("="*50)
        print(response['answer'])
        print("="*50)
        
        # Show retrieval summary
        retrieval_info = response.get('retrieval_analysis', {})
        if retrieval_info.get('total_results', 0) > 0:
            print(f"\n📊 Retrieval Summary:")
            print(f"   • Documents found: {retrieval_info['total_results']}")
            print(f"   • Semantic matches: {retrieval_info.get('semantic_strong', 0)}")
            print(f"   • Keyword matches: {retrieval_info.get('keyword_strong', 0)}")
            print(f"   • Context boosted: {retrieval_info.get('context_boosted', 0)}")
        
    else:
        print("Please provide --query or --interactive")
        ap.print_help()

if __name__ == "__main__":
    main()