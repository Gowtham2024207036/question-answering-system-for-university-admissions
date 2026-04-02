# pdf_qa_generator_batch_enhanced.py
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import requests
import time
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedBatchPDFQAGenerator:
    def __init__(self, workspace: str, base_url: str = "http://127.0.0.1:1234/v1", model_name: str = "openai/gpt-oss-20b"):
        self.workspace = Path(workspace)
        self.model_name = model_name
        self.base_url = base_url
        self.request_timeout = 120
        
        # Load chunks once
        self.all_chunks = self.load_chunks()
        logger.info(f"📚 Total chunks available: {len(self.all_chunks)}")
        
        # Build document metadata
        self.doc_metadata = self._build_document_metadata()
        
        # Test API
        self._test_api_connection()

    def load_chunks(self) -> List[Dict]:
        """Load all document chunks"""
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

    def _build_document_metadata(self) -> Dict[str, Dict]:
        """Build mapping of document IDs to metadata"""
        metadata = {}
        try:
            for chunk in self.all_chunks:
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

    def _test_api_connection(self):
        """Test API connection"""
        try:
            response = requests.get(f"{self.base_url}/models", timeout=10)
            if response.status_code == 200:
                logger.info(f"✅ Connected to LLM API")
            else:
                logger.warning(f"⚠️ API status {response.status_code}")
        except Exception as e:
            logger.error(f"❌ API connection failed: {e}")
            raise

    def _make_llm_request(self, prompt: str, max_retries: int = 2) -> Optional[str]:
        """Make LLM request with retry logic"""
        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "You are an expert at creating educational question-answer pairs from document text. Always respond with valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 800,
                    "stream": False
                }
                
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=self.request_timeout,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    response_data = response.json()
                    return response_data["choices"][0]["message"]["content"]
                else:
                    logger.warning(f"API returned status {response.status_code}, attempt {attempt + 1}")
                    if attempt < max_retries - 1:
                        time.sleep(2)
                        continue
                    
            except Exception as e:
                logger.warning(f"Request failed: {e}, attempt {attempt + 1}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
        
        return None

    def _build_citation_info(self, chunk: Dict, qa_type: str, generation_method: str, confidence: float) -> Dict:
        """Build comprehensive citation information"""
        doc_id = chunk.get('doc_id', 'unknown')
        doc_meta = self.doc_metadata.get(doc_id, {})
        
        return {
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

    def _format_page_range(self, pages: List[int]) -> str:
        """Format page range for display"""
        if not pages:
            return "unknown"
        if len(pages) == 1:
            return f"page {pages[0]}"
        else:
            return f"pages {min(pages)}-{max(pages)}"

    def analyze_chunk_content(self, text: str) -> str:
        """Analyze chunk content to determine the best QA type"""
        text_lower = text.lower()
        
        if any(kw in text_lower for kw in ['document', 'certificate', 'submit', 'required']):
            return 'document'
        elif any(kw in text_lower for kw in ['date', 'deadline', 'schedule', 'last date']):
            return 'dates'
        elif any(kw in text_lower for kw in ['eligibility', 'eligible', 'qualification', 'minimum']):
            return 'eligibility'
        elif any(kw in text_lower for kw in ['procedure', 'process', 'steps', 'how to']):
            return 'procedure'
        elif any(kw in text_lower for kw in ['fee', 'payment', 'cost', 'tuition']):
            return 'fees'
        elif any(kw in text_lower for kw in ['seat', 'allotment', 'counseling', 'choice']):
            return 'admission'
        else:
            return 'general'

    def generate_quality_qa(self, chunk: Dict) -> Optional[Dict]:
        """Generate high-quality QA pair using LLM"""
        text = chunk.get('text', '').strip()
        if len(text) < 80:  # Skip very short chunks
            return None
        
        # Clean and truncate text
        clean_text = re.sub(r'\s+', ' ', text[:1000]).strip()
        
        # Analyze content type
        content_type = self.analyze_chunk_content(clean_text)
        
        # Create context-aware prompt
        doc_name = chunk.get('filename', 'document')
        page_info = self._format_page_range(chunk.get('pages', []))
        
        prompts = {
            "document": f"""Create ONE specific question and answer about document requirements from this TNEA text:

            TEXT: {clean_text}

            Create a practical question that a student would ask about required documents. Make the answer clear and specific.

            Respond with JSON: {{"question": "specific question", "answer": "clear answer"}}""",

            "dates": f"""Create ONE specific question and answer about important dates or deadlines from this TNEA text:

            TEXT: {clean_text}

            Create a practical question about dates, deadlines, or schedules. Make the answer clear.

            Respond with JSON: {{"question": "date-related question", "answer": "answer with dates if available"}}""",

            "eligibility": f"""Create ONE specific question and answer about eligibility criteria from this TNEA text:

            TEXT: {clean_text}

            Create a practical question about eligibility requirements, marks, or qualifications.

            Respond with JSON: {{"question": "eligibility question", "answer": "clear eligibility criteria"}}""",

            "procedure": f"""Create ONE specific question and answer about procedures or steps from this TNEA text:

            TEXT: {clean_text}

            Create a practical "how to" or process question. Make the answer step-by-step if possible.

            Respond with JSON: {{"question": "procedure question", "answer": "step-by-step answer"}}""",

            "general": f"""Create ONE useful educational question and answer from this TNEA engineering admission text:

            TEXT: {clean_text}

            Create a practical question that would help students understand this information.

            Respond with JSON: {{"question": "relevant question", "answer": "informative answer"}}"""
        }
        
        prompt = prompts.get(content_type, prompts["general"])
        
        response_text = self._make_llm_request(prompt)
        
        if response_text:
            try:
                # Extract JSON from response
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    qa_data = json.loads(json_match.group())
                else:
                    qa_data = json.loads(response_text)
                
                if 'question' in qa_data and 'answer' in qa_data:
                    question = qa_data['question'].strip()
                    answer = qa_data['answer'].strip()
                    
                    # Validate QA pair quality
                    if len(question) > 15 and len(answer) > 20 and not question.lower().startswith('what information'):
                        return {
                            'question': question,
                            'answer': answer,
                            'source_text': text[:400],
                            'query_type': content_type,
                            'chunk_id': chunk.get('chunk_id', ''),
                            'doc_id': chunk.get('doc_id', ''),
                            'pages': chunk.get('pages', []),
                            'citation': self._build_citation_info(
                                chunk=chunk,
                                qa_type=content_type,
                                generation_method='llm_generated',
                                confidence=0.8
                            )
                        }
                
            except json.JSONDecodeError:
                logger.debug("Failed to parse LLM response as JSON")
        
        # Fallback: Create context-aware QA pair
        return self._create_contextual_fallback(text, chunk, content_type)

    def _create_contextual_fallback(self, text: str, chunk: Dict, content_type: str) -> Optional[Dict]:
        """Create better fallback QA pairs based on content type"""
        # Extract meaningful sentences
        sentences = re.split(r'[.!?]', text)
        meaningful_sentences = [s.strip() for s in sentences if len(s.strip()) > 25]
        
        if not meaningful_sentences:
            return None
        
        # Context-aware questions based on content type
        question_templates = {
            "document": [
                "What documents are required according to this section?",
                "Which certificates need to be submitted for this process?"
            ],
            "dates": [
                "What are the important dates mentioned here?",
                "When is the deadline specified in this section?"
            ],
            "eligibility": [
                "What eligibility criteria are described?",
                "What are the qualification requirements mentioned?"
            ],
            "procedure": [
                "What procedure is outlined in this section?",
                "What steps need to be followed according to this text?"
            ],
            "admission": [
                "What admission-related information is provided?",
                "What details are given about seat allotment or counseling?"
            ],
            "general": [
                "What key information is provided in this section?",
                "What are the main points described in this text?"
            ]
        }
        
        questions = question_templates.get(content_type, question_templates["general"])
        question = questions[0]  # Use first question template
        
        # Use the most meaningful sentence as answer
        answer = meaningful_sentences[0]
        
        return {
            'question': question,
            'answer': answer[:500],
            'source_text': text[:300],
            'query_type': content_type,
            'chunk_id': chunk.get('chunk_id', ''),
            'doc_id': chunk.get('doc_id', ''),
            'pages': chunk.get('pages', []),
            'citation': self._build_citation_info(
                chunk=chunk,
                qa_type=content_type,
                generation_method='fallback_extraction',
                confidence=0.6
            )
        }

    def process_batch(self, start_idx: int, batch_size: int, output_file: str, resume: bool = False, overwrite: bool = False):
        """Process a batch of chunks with quality QA generation"""
        end_idx = min(start_idx + batch_size, len(self.all_chunks))
        batch_chunks = self.all_chunks[start_idx:end_idx]
        
        output_path = self.workspace / output_file
        if output_path.exists() and not overwrite and not resume:
            logger.info(f"⏭️ Skipping batch (file exists): {output_file}")
            return []
        
        logger.info(f"🔄 Processing batch: chunks {start_idx}-{end_idx-1} ({len(batch_chunks)} chunks)")
        
        # Load existing QA pairs if resuming
        existing_qa_pairs = []
        if resume and output_path.exists():
            existing_qa_pairs = self._load_existing_qa_pairs(output_file)
            logger.info(f"📖 Resuming with {len(existing_qa_pairs)} existing QA pairs")
        
        qa_pairs = existing_qa_pairs.copy()
        processed_count = len(existing_qa_pairs)
        successful_count = 0
        
        for i in range(processed_count, len(batch_chunks)):
            chunk = batch_chunks[i]
            chunk_global_idx = start_idx + i
            
            if (i + 1) % 10 == 0:
                success_rate = (successful_count / (i + 1)) * 100
                logger.info(f"📊 Progress: {i + 1}/{len(batch_chunks)} chunks, Success: {success_rate:.1f}%")
            
            try:
                qa_pair = self.generate_quality_qa(chunk)
                if qa_pair:
                    qa_pairs.append(qa_pair)
                    successful_count += 1
                
                # Save progress every 25 chunks
                if (i + 1) % 25 == 0:
                    self._save_qa_pairs(qa_pairs, output_file)
                    logger.info(f"💾 Checkpoint: Saved {len(qa_pairs)} QA pairs")
                
                time.sleep(0.4)  # Slightly longer delay for better quality
                
            except Exception as e:
                logger.error(f"❌ Error processing chunk {chunk_global_idx}: {e}")
                continue
        
        # Final save
        self._save_qa_pairs(qa_pairs, output_file)
        
        success_rate = (successful_count / len(batch_chunks)) * 100
        logger.info(f"✅ Batch complete: {successful_count}/{len(batch_chunks)} chunks successful ({success_rate:.1f}%)")
        logger.info(f"🎯 Total QA pairs in {output_file}: {len(qa_pairs)}")
        
        return qa_pairs

    def _load_existing_qa_pairs(self, filepath: str) -> List[Dict]:
        """Load existing QA pairs from file"""
        qa_pairs = []
        try:
            with open(self.workspace / filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        qa_pairs.append(json.loads(line))
        except Exception as e:
            logger.warning(f"Could not load existing QA pairs: {e}")
        return qa_pairs

    def _save_qa_pairs(self, qa_pairs: List[Dict], output_file: str):
        """Save QA pairs to file"""
        output_path = self.workspace / output_file
        with open(output_path, 'w', encoding='utf-8') as f:
            for qa_pair in qa_pairs:
                f.write(json.dumps(qa_pair, ensure_ascii=False) + '\n')

def main():
    """Enhanced batch processing with quality QA generation"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced batch processing with quality QA generation")
    parser.add_argument("--workspace", default="./workspace", help="Workspace directory")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1", help="API URL")
    parser.add_argument("--batch-size", type=int, default=500, help="Chunks per batch")  # Smaller default
    parser.add_argument("--start-batch", type=int, default=0, help="Starting batch number")
    parser.add_argument("--resume", action="store_true", help="Resume from existing files")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    
    args = parser.parse_args()
    
    generator = EnhancedBatchPDFQAGenerator(
        workspace=args.workspace,
        base_url=args.base_url,
        model_name=args.model
    )
    
    total_chunks = len(generator.all_chunks)
    batch_size = args.batch_size
    
    print(f"🚀 ENHANCED BATCH PROCESSING STARTED")
    print(f"📊 Total chunks: {total_chunks}")
    print(f"📦 Batch size: {batch_size}")
    print(f"🔢 Total batches: {total_chunks // batch_size + 1}")
    print(f"🎯 Expected QA pairs: ~{total_chunks * 0.7:.0f} (70% success rate)")
    print("=" * 50)
    
    for batch_num in range(args.start_batch, total_chunks // batch_size + 1):
        start_idx = batch_num * batch_size
        output_file = f"quality_qa_batch_{batch_num:02d}.jsonl"
        
        print(f"\n🔄 Processing Batch {batch_num}: chunks {start_idx}-{start_idx + batch_size - 1}")
        
        generator.process_batch(
            start_idx=start_idx,
            batch_size=batch_size,
            output_file=output_file,
            resume=args.resume,
            overwrite=args.overwrite
        )
        
        print(f"✅ Batch {batch_num} completed")
        
        # Delay between batches
        if batch_num < total_chunks // batch_size:
            print("⏳ Waiting 10 seconds before next batch...")
            time.sleep(10)

if __name__ == "__main__":
    main()