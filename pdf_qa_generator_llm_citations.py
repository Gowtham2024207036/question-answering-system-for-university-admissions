import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import requests
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFQAGeneratorLLM:
    def __init__(self, workspace: str, base_url: str = "http://127.0.0.1:1234/v1", model_name: str = "openai/gpt-oss-20b"):
        self.workspace = Path(workspace)
        self.qa_pairs = []
        self.chunks = self.load_chunks()
        self.model_name = model_name
        self.base_url = base_url
        self.request_timeout = 120  # Increased timeout
        
        # Build document metadata mapping
        self.doc_metadata = self._build_document_metadata()
        
        # Test API connection
        self._test_api_connection()

    def _test_api_connection(self):
        """Test API connection with better error handling"""
        try:
            response = requests.get(f"{self.base_url}/models", timeout=10)
            if response.status_code == 200:
                logger.info(f"✅ Connected to local LLM API at {self.base_url}")
                models = response.json().get('data', [])
                if models:
                    logger.info(f"📋 Available models: {[m['id'] for m in models]}")
            else:
                logger.warning(f"⚠️ API returned status {response.status_code}")
                logger.debug(f"Response: {response.text}")
        except Exception as e:
            logger.error(f"❌ Failed to connect to LLM API: {e}")
            raise

    def _build_document_metadata(self) -> Dict[str, Dict]:
        """Build mapping of document IDs to metadata"""
        metadata = {}
        try:
            for chunk in self.chunks:
                doc_id = chunk.get('doc_id')
                if doc_id and doc_id not in metadata:
                    metadata[doc_id] = {
                        'doc_id': doc_id,
                        'filename': chunk.get('filename', ''),
                        'title': chunk.get('title', ''),
                        'total_pages': chunk.get('total_pages', 0),
                        'source_file': chunk.get('source_file', '')
                    }
            logger.info(f"📄 Built metadata for {len(metadata)} documents")
        except Exception as e:
            logger.error(f"❌ Failed to build document metadata: {e}")
        
        return metadata

    def load_chunks(self) -> List[Dict]:
        """Load document chunks from chunks.jsonl"""
        chunks_file = self.workspace / "chunks.jsonl"
        chunks = []
        
        try:
            with open(chunks_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        chunks.append(json.loads(line))
            logger.info(f"📚 Loaded {len(chunks)} document chunks")
        except Exception as e:
            logger.error(f"❌ Failed to load chunks: {e}")
        
        return chunks
    
    def _build_citation_info(self, chunk: Dict, qa_type: str, generation_method: str, confidence: float) -> Dict:
        """Build comprehensive citation information"""
        doc_id = chunk.get('doc_id', 'unknown')
        doc_meta = self.doc_metadata.get(doc_id, {})
        
        citation = {
            'document': {
                'doc_id': doc_id,
                'filename': doc_meta.get('filename', chunk.get('filename', '')),
                'title': doc_meta.get('title', chunk.get('title', '')),
                'source_file': doc_meta.get('source_file', chunk.get('source_file', ''))
            },
            'location': {
                'chunk_id': chunk.get('chunk_id', ''),
                'pages': chunk.get('pages', []),
                'page_range': self._format_page_range(chunk.get('pages', [])),
                'total_pages': doc_meta.get('total_pages', chunk.get('total_pages', 0))
            },
            'extraction': {
                'type': generation_method,
                'method': 'llm_analysis' if generation_method == 'llm_generated' else 'pattern_fallback',
                'confidence': confidence,
                'model_used': self.model_name if generation_method == 'llm_generated' else None,
                'query_type': qa_type,
                'timestamp': datetime.now().isoformat()
            }
        }
        
        return citation
    
    def _format_page_range(self, pages: List[int]) -> str:
        """Format page range for display"""
        if not pages:
            return "unknown"
        if len(pages) == 1:
            return f"page {pages[0]}"
        else:
            return f"pages {min(pages)}-{max(pages)}"
    
    def _make_llm_request(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Make LLM request with retry logic and better error handling"""
        for attempt in range(max_retries):
            try:
                # Try different API formats
                api_payloads = [
                    # Format 1: Standard OpenAI format
                    {
                        "model": self.model_name,
                        "messages": [
                            {"role": "system", "content": "You are a helpful assistant that creates educational question-answer pairs. Always respond with valid JSON."},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.3,
                        "max_tokens": 800,
                        "stream": False
                    },
                    # Format 2: Simpler format
                    {
                        "model": self.model_name,
                        "prompt": prompt,
                        "temperature": 0.3,
                        "max_tokens": 800,
                        "stream": False
                    }
                ]
                
                for payload in api_payloads:
                    try:
                        logger.debug(f"Attempting API request with payload format...")
                        response = requests.post(
                            f"{self.base_url}/completions" if "prompt" in payload else f"{self.base_url}/chat/completions",
                            json=payload,
                            timeout=self.request_timeout,
                            headers={"Content-Type": "application/json"}
                        )
                        
                        if response.status_code == 200:
                            response_data = response.json()
                            if "choices" in response_data:
                                if "message" in response_data["choices"][0]:
                                    return response_data["choices"][0]["message"]["content"]
                                else:
                                    return response_data["choices"][0]["text"]
                            else:
                                # Try direct response
                                return response_data.get("response", response.text)
                        elif response.status_code == 400:
                            logger.debug(f"API format rejected, trying next format...")
                            continue
                        else:
                            logger.warning(f"API returned status {response.status_code}")
                    except Exception as e:
                        logger.debug(f"API format failed: {e}")
                        continue
                
                # If all formats fail
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning(f"Retry {attempt + 1}/{max_retries} after {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                    
            except requests.exceptions.Timeout:
                logger.warning(f"⏰ Request timeout (attempt {attempt + 1})")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
            except Exception as e:
                logger.error(f"❌ Request failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
        
        return None
    
    def generate_qa_with_llm(self, text: str, chunk: Dict, qa_type: str) -> List[Dict]:
        """Generate QA pairs using local LLM with better error handling"""
        if len(text) < 50:
            return []
        
        # Clean and truncate text to avoid token limits
        clean_text = self._clean_text_for_llm(text[:800])  # Reduced from 1200 to 800
        
        try:
            # Simplified prompts
            prompts = {
                "document": f"""Create 1 question and answer about document requirements from this text:

                {clean_text}

                Respond with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}""",
                
                "dates": f"""Create 1 question and answer about dates or deadlines from this text:

                {clean_text}

                Respond with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}""",
                
                "eligibility": f"""Create 1 question and answer about eligibility from this text:

                {clean_text}

                Respond with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}""",
                
                "procedure": f"""Create 1 question and answer about procedures from this text:

                {clean_text}

                Respond with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}""",
                
                "general": f"""Create 1 educational question and answer from this text:

                {clean_text}

                Respond with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}"""
            }
            
            prompt = prompts.get(qa_type, prompts["general"])
            
            response_text = self._make_llm_request(prompt)
            
            if not response_text:
                logger.debug(f"LLM request failed for {qa_type}, using fallback")
                return self._create_fallback_qa(text, chunk, qa_type)
            
            # Parse JSON response
            try:
                # Extract JSON from response
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    qa_data = json.loads(json_match.group())
                else:
                    qa_data = json.loads(response_text)
                
                qa_pairs = []
                for qa in qa_data.get('qa_pairs', []):
                    if 'question' in qa and 'answer' in qa:
                        # Validate the QA pair
                        if len(qa['question']) > 8 and len(qa['answer']) > 10:
                            qa_pairs.append({
                                'question': qa['question'].strip(),
                                'answer': qa['answer'].strip(),
                                'source_text': text[:300],
                                'query_type': qa_type,
                                'chunk_id': chunk.get('chunk_id', ''),
                                'doc_id': chunk.get('doc_id', ''),
                                'pages': chunk.get('pages', []),
                                'citation': self._build_citation_info(
                                    chunk=chunk,
                                    qa_type=qa_type,
                                    generation_method='llm_generated',
                                    confidence=0.8
                                )
                            })
                
                if qa_pairs:
                    logger.debug(f"✅ Generated {len(qa_pairs)} QA pairs for {qa_type}")
                return qa_pairs
                
            except json.JSONDecodeError as e:
                logger.warning(f"❌ Failed to parse LLM JSON response: {e}")
                logger.debug(f"Raw response: {response_text[:200]}...")
                return self._create_fallback_qa(text, chunk, qa_type)
                
        except Exception as e:
            logger.error(f"❌ LLM generation failed: {e}")
            return self._create_fallback_qa(text, chunk, qa_type)
    
    def _clean_text_for_llm(self, text: str) -> str:
        """Clean text for LLM processing"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters that might break JSON
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        return text.strip()
    
    def _create_fallback_qa(self, text: str, chunk: Dict, qa_type: str) -> List[Dict]:
        """Create fallback QA pairs when LLM fails"""
        questions_map = {
            "document": ["What documents are required?"],
            "dates": ["What are the important dates?"],
            "eligibility": ["What are the eligibility criteria?"],
            "procedure": ["What is the procedure?"],
            "general": ["What information is provided?"]
        }
        
        fallback_questions = questions_map.get(qa_type, questions_map["general"])
        
        # Extract the most relevant sentence for answer
        sentences = re.split(r'[.!?]', text)
        relevant_sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        qa_pairs = []
        for question in fallback_questions[:1]:  # Use only first question
            if relevant_sentences:
                answer = relevant_sentences[0]
                qa_pairs.append({
                    'question': question,
                    'answer': answer[:500],  # Limit answer length
                    'source_text': text[:300],
                    'query_type': qa_type,
                    'chunk_id': chunk.get('chunk_id', ''),
                    'doc_id': chunk.get('doc_id', ''),
                    'pages': chunk.get('pages', []),
                    'citation': self._build_citation_info(
                        chunk=chunk,
                        qa_type=qa_type,
                        generation_method='fallback_extraction',
                        confidence=0.5
                    )
                })
        
        return qa_pairs
    
    def analyze_chunk_content(self, text: str) -> List[str]:
        """Analyze chunk content to determine what types of QA pairs to generate"""
        content_types = []
        
        text_lower = text.lower()
        
        # Simple keyword matching
        if any(kw in text_lower for kw in ['document', 'certificate', 'submit']):
            content_types.append('document')
        elif any(kw in text_lower for kw in ['date', 'deadline', 'schedule']):
            content_types.append('dates')
        elif any(kw in text_lower for kw in ['eligibility', 'eligible', 'qualification']):
            content_types.append('eligibility')
        elif any(kw in text_lower for kw in ['procedure', 'process', 'steps']):
            content_types.append('procedure')
        
        # If no specific type detected, use general
        if not content_types:
            content_types.append('general')
        
        return content_types[:1]  # Only one type per chunk to reduce API calls
    
    def extract_qa_from_chunk(self, chunk: Dict) -> List[Dict]:
        """Extract QA pairs from a single document chunk using LLM"""
        text = chunk.get('text', '').strip()
        if len(text) < 80:  # Increased minimum length
            return []
        
        # Skip chunks that are too long (might cause token limits)
        if len(text) > 2000:
            text = text[:2000]  # Truncate very long chunks
        
        qa_pairs = []
        
        # Analyze content to determine what to generate
        content_types = self.analyze_chunk_content(text)
        
        # Generate QA pairs for the detected content type
        for content_type in content_types:
            generated_qa = self.generate_qa_with_llm(text, chunk, content_type)
            qa_pairs.extend(generated_qa)
            
            # Increased delay to avoid rate limiting
            time.sleep(0.5)
        
        return qa_pairs
    
    def generate_qa_dataset(self, output_file: str = "llm_qa_dataset.jsonl", 
                          max_chunks: Optional[int] = None,
                          batch_size: int = 10):
        """Generate QA dataset using local LLM"""
        logger.info(f"🤖 Generating QA pairs using {self.model_name}...")
        
        chunks_to_process = self.chunks
        if max_chunks:
            chunks_to_process = self.chunks[:max_chunks]
            logger.info(f"Processing first {max_chunks} chunks")
        
        total_qa_pairs = 0
        successful_chunks = 0
        failed_chunks = 0
        
        for i, chunk in enumerate(chunks_to_process):
            if (i + 1) % batch_size == 0:
                success_rate = (successful_chunks / (i + 1)) * 100
                logger.info(f"📊 Processed {i + 1}/{len(chunks_to_process)} chunks...")
                logger.info(f"🎯 Generated {total_qa_pairs} QA pairs, Success rate: {success_rate:.1f}%")
            
            try:
                qa_pairs = self.extract_qa_from_chunk(chunk)
                if qa_pairs:
                    self.qa_pairs.extend(qa_pairs)
                    total_qa_pairs += len(qa_pairs)
                    successful_chunks += 1
                else:
                    failed_chunks += 1
            except Exception as e:
                logger.error(f"❌ Error processing chunk {i}: {e}")
                failed_chunks += 1
                continue
        
        # Remove duplicates
        unique_qa_pairs = self._deduplicate_qa_pairs()
        self.qa_pairs = unique_qa_pairs
        
        # Save dataset
        self._save_dataset(output_file)
        
        # Generate report
        self._generate_report(total_qa_pairs, successful_chunks, failed_chunks, output_file, len(chunks_to_process))
        
        return self.qa_pairs
    
    def _deduplicate_qa_pairs(self) -> List[Dict]:
        """Remove duplicate QA pairs"""
        unique_qa_pairs = []
        seen_questions = set()
        
        for qa in self.qa_pairs:
            question_key = qa['question'][:50].lower().strip()
            if question_key not in seen_questions:
                unique_qa_pairs.append(qa)
                seen_questions.add(question_key)
        
        logger.info(f"🔄 Deduplication: {len(self.qa_pairs)} -> {len(unique_qa_pairs)}")
        return unique_qa_pairs
    
    def _save_dataset(self, output_file: str):
        """Save QA dataset to JSONL file"""
        output_path = self.workspace / output_file
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa_pair in self.qa_pairs:
                f.write(json.dumps(qa_pair, ensure_ascii=False) + '\n')
        
        logger.info(f"💾 Saved {len(self.qa_pairs)} QA pairs to {output_path}")

    def _generate_report(self, total_extracted: int, successful_chunks: int, failed_chunks: int,
                        output_file: str, total_chunks: int):
        """Generate extraction report"""
        report = {
            'extraction_summary': {
                'total_chunks_processed': total_chunks,
                'successful_chunks': successful_chunks,
                'failed_chunks': failed_chunks,
                'success_rate': (successful_chunks / total_chunks * 100) if total_chunks > 0 else 0,
                'total_qa_extracted': total_extracted,
                'unique_qa_pairs': len(self.qa_pairs),
                'output_file': output_file,
                'model_used': self.model_name,
                'api_endpoint': self.base_url,
                'extracted_at': datetime.now().isoformat()
            },
            'generation_quality': {
                'llm_generated': len([p for p in self.qa_pairs if p['citation']['extraction']['type'] == 'llm_generated']),
                'fallback_extraction': len([p for p in self.qa_pairs if p['citation']['extraction']['type'] == 'fallback_extraction']),
            }
        }
        
        # Save report
        report_file = output_file.replace('.jsonl', '_report.json')
        with open(self.workspace / report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📊 Extraction report saved to {report_file}")
        
        # Print summary
        print(f"\n🎉 QA GENERATION COMPLETE!")
        print(f"📊 Processed: {total_chunks} chunks")
        print(f"✅ Successful: {successful_chunks} chunks ({report['extraction_summary']['success_rate']:.1f}%)")
        print(f"❌ Failed: {failed_chunks} chunks")
        print(f"🎯 Unique QA pairs: {len(self.qa_pairs)}")
        print(f"🔧 LLM generated: {report['generation_quality']['llm_generated']}")
        print(f"🔄 Fallback: {report['generation_quality']['fallback_extraction']}")

def main():
    """Generate QA dataset using local LLM with better error handling"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate QA pairs using local LLM")
    parser.add_argument("--workspace", default="./workspace", help="Workspace directory")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Model name to use")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1", help="API base URL")
    parser.add_argument("--max-chunks", type=int, default=50, help="Limit number of chunks to process")  # Default to 50
    parser.add_argument("--output", default="llm_qa_fixed.jsonl", help="Output filename")
    parser.add_argument("--batch-size", type=int, default=10, help="Progress update frequency")
    
    args = parser.parse_args()
    
    print("🚀 Fixed LLM-Powered PDF QA Generator")
    print("=" * 50)
    print(f"🤖 Model: {args.model}")
    print(f"🌐 API: {args.base_url}")
    print(f"📁 Workspace: {args.workspace}")
    print(f"📊 Processing: {args.max_chunks} chunks")
    print("=" * 50)
    
    try:
        generator = PDFQAGeneratorLLM(
            workspace=args.workspace,
            base_url=args.base_url,
            model_name=args.model
        )
        generator.generate_qa_dataset(
            output_file=args.output,
            max_chunks=args.max_chunks,
            batch_size=args.batch_size
        )
    except Exception as e:
        logger.error(f"❌ Failed to initialize generator: {e}")

if __name__ == "__main__":
    main()