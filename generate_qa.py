import time
import json
import pickle
import os
import re
import sys
from typing import List, Dict, Optional
from dataclasses import dataclass
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

@dataclass
class QAGenerationConfig:
    # Model settings
    MODEL_ENDPOINT: str = "http://127.0.0.1:1234/v1/chat/completions"
    PRIMARY_MODEL: str = "mistralai/mistral-7b-instruct-v0.3"
    FALLBACK_MODEL: str = "microsoft/phi-4-mini-reasoning"
    
    
    # Generation settings
    MAX_QA_PER_CHUNK: int = 2
    MAX_RETRIES: int = 3
    BASE_TIMEOUT: int = 90
    MAX_TIMEOUT: int = 180
    
    # Checkpoint settings
    CHECKPOINT_DIR: str = "qa_checkpoints"
    CHECKPOINT_INTERVAL: int = 10

class DebugQAGenerator:
    def __init__(self, config: QAGenerationConfig = None):
        self.config = config or QAGenerationConfig()
        self.session = self._create_robust_session()
        self.qa_pairs = []
        
        # Create checkpoint directory
        os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
    
    def _create_robust_session(self):
        """Create HTTP session with retry strategy"""
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session = requests.Session()
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    def load_chunks(self, chunks_file: str = "workspace/chunks.jsonl") -> List[Dict]:
        """Load chunks from JSONL file with detailed debugging"""
        chunks = []
        try:
            with open(chunks_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        chunk = json.loads(line)
                        chunks.append(chunk)
                        
                        # Debug: Show first chunk structure
                        if line_num == 1:
                            print("🔍 FIRST CHUNK STRUCTURE:")
                            print(f"  Keys: {list(chunk.keys())}")
                            if 'text' in chunk:
                                text_preview = chunk['text'][:100] + "..." if len(chunk['text']) > 100 else chunk['text']
                                print(f"  Text preview: {text_preview}")
                            else:
                                print("No 'text' field found!")
                                
                    except json.JSONDecodeError as e:
                        print(f" SON error in line {line_num}: {e}")
                        continue
            print(f" Loaded {len(chunks)} chunks from {chunks_file}")
            return chunks
        except FileNotFoundError:
            print(f" Chunks file not found: {chunks_file}")
            return []
        except Exception as e:
            print(f" Error loading {chunks_file}: {e}")
            return []
    
    def test_connection(self):
        """Test connection to LM Studio"""
        print("🔌 Testing LM Studio connection...")
        try:
            response = self.session.get(
                "http://127.0.0.1:1234/v1/models",
                timeout=10
            )
            if response.status_code == 200:
                models = response.json()
                print(f"Connected to LM Studio. Available models: {[m['id'] for m in models['data']]}")
                return True
            else:
                print(f"Connection failed: HTTP {response.status_code}")
                return False
        except Exception as e:
            print(f" Cannot connect to LM Studio: {e}")
            print(" Make sure LM Studio is running on http://127.0.0.1:1234")
            return False
    
    def generate_qa_prompt(self, chunk_text: str, num_qa: int = None) -> str:
        """Generate the prompt for QA generation"""
        if num_qa is None:
            num_qa = self.config.MAX_QA_PER_CHUNK
            
        prompt = f"""Based on the following text, generate exactly {num_qa} question-answer pairs.
Keep questions concise and directly answerable from the text.

Text: {chunk_text}

Generate in this exact format:
Q: question here?
A: answer here.

Q: second question?
A: second answer.

Focus on key facts and important information."""
        
        print(f"📝 Prompt length: {len(prompt)} characters")
        return prompt
    
    def call_llm_api(self, prompt: str, timeout: int, model: str = None) -> Optional[str]:
        """Make API call to LLM with detailed debugging"""
        if model is None:
            model = self.config.PRIMARY_MODEL
            
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 512,
            "temperature": 0.3,
            "top_p": 0.9
        }
        
        print(f"🤖 Calling {model} with {len(prompt)} chars prompt...")
        
        try:
            response = self.session.post(
                self.config.MODEL_ENDPOINT,
                json=payload,
                timeout=timeout
            )
            print(f"📡 Response status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                print(f"✅ Received response: {len(content)} characters")
                return content
            else:
                print(f"❌ API error: {response.status_code} - {response.text}")
                return None
                
        except requests.exceptions.Timeout:
            print(f"⌛ Timeout after {timeout} seconds")
            raise TimeoutError(f"API call timed out after {timeout} seconds")
        except requests.exceptions.ConnectionError:
            print("🔌 Connection error - is LM Studio running?")
            raise ConnectionError("Cannot connect to LM Studio server")
        except Exception as e:
            print(f"❌ API call failed: {str(e)}")
            raise Exception(f"API call failed: {str(e)}")
    
    def parse_qa_pairs(self, text: str) -> List[Dict]:
        """Parse LLM response into structured QA pairs with debugging"""
        print(f"🔍 Parsing response: {text[:200]}...")
        
        qa_pairs = []
        
        # Multiple parsing strategies
        patterns = [
            r'Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*Q:|\s*$)',  # Q: ... A: ...
            r'Question:\s*(.*?)\s*Answer:\s*(.*?)(?=\s*Question:|\s*$)',  # Question: ... Answer: ...
            r'(\d+\.\s*.*?\?)\s*(.*?)(?=\d+\.|\s*$)',  # 1. Question? Answer
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
            if matches:
                print(f"✅ Found {len(matches)} QA pairs with pattern: {pattern}")
                for i, (question, answer) in enumerate(matches):
                    if question.strip() and answer.strip():
                        qa_pairs.append({
                            "question": question.strip(),
                            "answer": answer.strip(),
                            "source": "generated"
                        })
                        print(f"  Q{i+1}: {question.strip()[:50]}...")
                break
        
        if not qa_pairs:
            print("❌ No QA pairs parsed. Raw response:")
            print(text)
            
        return qa_pairs
    
    def test_single_chunk(self, chunk: Dict, chunk_id: int = 0):
        """Test generation on a single chunk"""
        print(f"\n🧪 TESTING CHUNK {chunk_id}")
        print("=" * 50)
        
        chunk_text = chunk.get('text', '')
        print(f"Chunk text length: {len(chunk_text)}")
        print(f"Chunk text preview: {chunk_text[:100]}...")
        
        if not chunk_text.strip():
            print("❌ Empty chunk text")
            return
        
        prompt = self.generate_qa_prompt(chunk_text)
        print(f"Prompt preview: {prompt[:100]}...")
        
        try:
            response = self.call_llm_api(prompt, timeout=30)
            if response:
                qa_pairs = self.parse_qa_pairs(response)
                print(f"🎯 Generated {len(qa_pairs)} QA pairs")
                for i, qa in enumerate(qa_pairs):
                    print(f"  {i+1}. Q: {qa['question']}")
                    print(f"     A: {qa['answer']}")
            else:
                print("❌ No response from API")
                
        except Exception as e:
            print(f"💥 Test failed: {e}")
    
    def generate_for_chunk(self, chunk: Dict, chunk_id: int) -> List[Dict]:
        """Generate QA pairs for a single chunk with retry logic"""
        chunk_text = chunk.get('text', '')
        if not chunk_text.strip():
            print(f"⚠️  Chunk {chunk_id}: Empty text")
            return []
        
        prompt = self.generate_qa_prompt(chunk_text)
        
        for attempt in range(self.config.MAX_RETRIES):
            try:
                timeout = min(self.config.BASE_TIMEOUT * (attempt + 1), self.config.MAX_TIMEOUT)
                print(f"🔄 Chunk {chunk_id}, attempt {attempt + 1}")
                
                response_text = self.call_llm_api(prompt, timeout)
                
                if response_text:
                    qa_pairs = self.parse_qa_pairs(response_text)
                    if qa_pairs:
                        print(f"✅ Chunk {chunk_id}: Generated {len(qa_pairs)} QA pairs")
                        return qa_pairs
                    else:
                        print(f"⚠️  Chunk {chunk_id}: No QA pairs parsed")
                        return []
                else:
                    print(f"❌ Chunk {chunk_id}: No API response")
                        
            except TimeoutError as e:
                print(f"⌛ Chunk {chunk_id}, attempt {attempt + 1}: {e}")
                if attempt < self.config.MAX_RETRIES - 1:
                    wait_time = (2 ** attempt) * 10
                    print(f"⏳ Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    
            except Exception as e:
                print(f"❌ Chunk {chunk_id}, attempt {attempt + 1}: {e}")
                break
        
        print(f"💥 Chunk {chunk_id}: All retries failed")
        return []
    
    def save_checkpoint(self, chunk_id: int):
        """Save progress checkpoint"""
        checkpoint_file = os.path.join(
            self.config.CHECKPOINT_DIR, 
            f"checkpoint_{chunk_id:06d}.pkl"
        )
        
        with open(checkpoint_file, 'wb') as f:
            pickle.dump({
                'last_chunk': chunk_id,
                'qa_pairs': self.qa_pairs,
                'timestamp': time.time()
            }, f)
        
        print(f"💾 Checkpoint saved: {checkpoint_file}")
    
    def generate_qa_dataset(self, chunks: List[Dict], start_from: int = 0) -> List[Dict]:
        """Main method to generate QA dataset from chunks"""
        total_chunks = len(chunks)
        
        print(f"🚀 Starting generation from chunk {start_from}/{total_chunks}")
        
        # Test first chunk only
        if start_from == 0 and chunks:
            self.test_single_chunk(chunks[0], 0)
            proceed = input("\n▶️  Continue with full generation? (y/n): ")
            if proceed.lower() != 'y':
                print("⏹️  Stopping as requested")
                return []
        
        # Process chunks
        for chunk_id in range(start_from, min(start_from + 5, total_chunks)):  # Limit to 5 for testing
            chunk = chunks[chunk_id]
            
            try:
                qa_pairs = self.generate_for_chunk(chunk, chunk_id)
                
                # Add metadata to QA pairs
                for qa in qa_pairs:
                    qa.update({
                        "chunk_id": chunk_id,
                        "doc_id": chunk.get('doc_id', ''),
                        "page": chunk.get('page', ''),
                        "timestamp": time.time()
                    })
                
                self.qa_pairs.extend(qa_pairs)
                self.save_checkpoint(chunk_id)
                    
            except Exception as e:
                print(f"💥 Critical error at chunk {chunk_id}: {e}")
                continue
        
        return self.qa_pairs
    
    def save_final_dataset(self, output_file: str = "workspace/qa_dataset.jsonl"):
        """Save final dataset in JSONL format"""
        os.makedirs("workspace", exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for qa in self.qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + '\n')
        
        print(f"🎉 Final dataset saved: {output_file}")
        print(f"📈 Total QA pairs generated: {len(self.qa_pairs)}")

def main():
    """Main execution function"""
    print("🐛 DEBUG QA Generation Pipeline")
    print("=" * 50)
    
    # Initialize generator
    generator = DebugQAGenerator()
    
    # Test connection first
    if not generator.test_connection():
        print("❌ Cannot proceed without LM Studio connection")
        return
    
    # Load chunks
    print("\n📁 Loading chunks...")
    chunks = generator.load_chunks("workspace/chunks.jsonl")
    if not chunks:
        print("❌ No chunks loaded")
        return
    
    # Generate QA pairs (limited to 5 chunks for testing)
    print(f"\n🎯 Generating QA pairs for first 5 chunks...")
    qa_dataset = generator.generate_qa_dataset(chunks, start_from=0)
    
    # Save results
    generator.save_final_dataset("workspace/qa_dataset_debug.jsonl")
    
    print("\n📊 DEBUG SUMMARY")
    print("=" * 30)
    print(f"Chunks processed: 5")
    print(f"QA pairs generated: {len(qa_dataset)}")
    
    if qa_dataset:
        print("\n✅ SUCCESS! First few QA pairs:")
        for i, qa in enumerate(qa_dataset[:3]):
            print(f"  {i+1}. Q: {qa['question']}")
            print(f"     A: {qa['answer']}")
    else:
        print("\n❌ FAILED: No QA pairs generated")
        print("💡 Check the debug output above for issues")

if __name__ == "__main__":
    main()