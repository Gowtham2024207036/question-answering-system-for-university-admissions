

import os, json, re, argparse, hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Enhanced citation patterns for Tamil Nadu documents
CITE_PATTERNS = [
    re.compile(r"\[([A-Za-z0-9_\-]+)\s*[pP]\.?\s*(\d+)\]"),  # [doc_id p.12]
    re.compile(r"\[([A-Za-z0-9_\-]+),\s*[Pp]age\s*(\d+)\]"),  # [doc_id, Page 12]
    re.compile(r"\(([A-Za-z0-9_\-]+)\s*[pP]\.?\s*(\d+)\)"),  # (doc_id p.12)
    re.compile(r"\(([A-Za-z0-9_\-]+),\s*[Pp]age\s*(\d+)\)"),  # (doc_id, Page 12)
]

class PostProcessor:
    def __init__(self, workspace: Path):
        self.workspace = Path(workspace)
        self.chunk_texts = self.load_chunks_map()
        self.chunk_metadata = self.load_chunk_metadata()
    
    def load_chunks_map(self):
        """Load all chunks for citation verification"""
        chunk_texts = defaultdict(list)
        chunks_file = self.workspace / "chunks.jsonl"
        
        if not chunks_file.exists():
            logger.error("chunks.jsonl not found in workspace")
            return chunk_texts
        
        try:
            with open(chunks_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        chunk = json.loads(line.strip())
                        doc_id = chunk.get("doc_id", "unknown")
                        pages = chunk.get("pages", [])
                        text = chunk.get("text", "")
                        chunk_id = chunk.get("chunk_id", "")
                        
                        for page in pages:
                            key = (doc_id, int(page))
                            chunk_texts[key].append({
                                "text": text,
                                "chunk_id": chunk_id,
                                "start_word": chunk.get("start_word", 0),
                                "end_word": chunk.get("end_word", 0)
                            })
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON in chunks.jsonl line {line_num}: {e}")
                        continue
            
            logger.info(f"Loaded {len(chunk_texts)} document-page mappings")
            return chunk_texts
            
        except Exception as e:
            logger.error(f"Failed to load chunks: {e}")
            return chunk_texts
    
    def load_chunk_metadata(self):
        """Load additional chunk metadata for better context"""
        metadata = {}
        chunks_file = self.workspace / "chunks.jsonl"
        
        if chunks_file.exists():
            with open(chunks_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        chunk = json.loads(line.strip())
                        chunk_id = chunk.get("chunk_id")
                        if chunk_id:
                            metadata[chunk_id] = {
                                "doc_id": chunk.get("doc_id"),
                                "pages": chunk.get("pages", []),
                                "text_length": len(chunk.get("text", "")),
                                "has_content": bool(chunk.get("text", "").strip())
                            }
                    except:
                        continue
        return metadata
    
    def extract_citations(self, answer_text: str):
        """Extract all citations from answer text using multiple patterns"""
        citations = []
        
        for pattern in CITE_PATTERNS:
            matches = pattern.findall(answer_text)
            for doc_id, page_str in matches:
                try:
                    page = int(page_str)
                    citations.append({
                        "doc_id": doc_id,
                        "page": page,
                        "pattern": pattern.pattern,
                        "full_match": f"[{doc_id} p.{page}]"
                    })
                except ValueError:
                    logger.warning(f"Invalid page number: {page_str} in citation")
                    continue
        
        # Remove duplicates while preserving order
        unique_citations = []
        seen = set()
        for cite in citations:
            key = (cite["doc_id"], cite["page"])
            if key not in seen:
                unique_citations.append(cite)
                seen.add(key)
        
        logger.info(f"Extracted {len(unique_citations)} unique citations")
        return unique_citations
    
    def verify_citations(self, answer_text: str, retrieved_chunks: list = None):
        """
        Verify citations against actual document content
        retrieved_chunks: Optional list of chunks from retrieval for additional context
        """
        citations = self.extract_citations(answer_text)
        verification_results = []
        answer_lower = answer_text.lower()
        
        for citation in citations:
            doc_id = citation["doc_id"]
            page = citation["page"]
            key = (doc_id, page)
            
            # Check if this document-page exists in our chunks
            chunks_for_page = self.chunk_texts.get(key, [])
            
            verified = False
            confidence = 0.0
            matching_snippets = []
            best_match_chunk = None
            
            if chunks_for_page:
                # We have chunks for this document-page
                verified = True
                confidence = 1.0
                best_match_chunk = chunks_for_page[0]  # Use first chunk for this page
                matching_snippets = [chunk["text"][:500] for chunk in chunks_for_page[:2]]
                
                # Try to find the most relevant chunk based on content overlap
                for chunk in chunks_for_page:
                    chunk_text = chunk["text"].lower()
                    # Simple content matching heuristic
                    if any(phrase in chunk_text for phrase in answer_lower.split()[:10] if len(phrase) > 4):
                        best_match_chunk = chunk
                        confidence = min(1.0, confidence + 0.2)
                        break
            else:
                # Document-page not found, check if we have the document at all
                doc_exists = any(doc_id == key[0] for key in self.chunk_texts.keys())
                if doc_exists:
                    # Document exists but specific page not found
                    confidence = 0.3
                    verified = False
                else:
                    # Document doesn't exist
                    confidence = 0.0
                    verified = False
            
            # Additional verification using retrieved chunks
            if retrieved_chunks:
                for chunk in retrieved_chunks:
                    if (chunk.get("doc_id") == doc_id and 
                        page in chunk.get("pages", [])):
                        confidence = max(confidence, 0.8)
                        verified = True
                        if not best_match_chunk:
                            best_match_chunk = {
                                "text": chunk.get("text", ""),
                                "chunk_id": chunk.get("chunk_id", ""),
                                "start_word": chunk.get("start_word", 0),
                                "end_word": chunk.get("end_word", 0)
                            }
                        break
            
            verification_results.append({
                "doc_id": doc_id,
                "page": page,
                "verified": verified,
                "confidence": round(confidence, 2),
                "best_match_chunk": best_match_chunk,
                "matching_snippets": matching_snippets,
                "document_exists": any(doc_id == key[0] for key in self.chunk_texts.keys()),
                "page_exists": bool(chunks_for_page)
            })
        
        return verification_results
    
    def calculate_answer_quality(self, answer_text: str, verification_results: list):
        """Calculate overall answer quality score"""
        if not answer_text or not answer_text.strip():
            return 0.0
        
        total_score = 0.0
        factors = []
        
        # Citation quality (40%)
        if verification_results:
            citation_score = sum(result["confidence"] for result in verification_results) / len(verification_results)
            total_score += citation_score * 0.4
            factors.append(f"citation_quality={citation_score:.2f}")
        else:
            factors.append("no_citations")
        
        # Answer length and structure (30%)
        answer_length = len(answer_text)
        length_score = min(1.0, answer_length / 500)  # Normalize to 0-1
        total_score += length_score * 0.3
        factors.append(f"length_score={length_score:.2f}")
        
        # Content indicators (30%)
        content_indicators = [
            "according", "based on", "document", "page", "stated", "mentioned",
            "eligibility", "criteria", "required", "documents", "dates", "schedule"
        ]
        content_matches = sum(1 for indicator in content_indicators if indicator in answer_text.lower())
        content_score = min(1.0, content_matches / 5)
        total_score += content_score * 0.3
        factors.append(f"content_score={content_score:.2f}")
        
        logger.info(f"Answer quality: {total_score:.2f} ({', '.join(factors)})")
        return round(total_score, 2)
    
    def generate_provenance_report(self, verification_results: list):
        """Generate a detailed provenance report"""
        provenance = {
            "verified_citations": [],
            "unverified_citations": [],
            "missing_documents": [],
            "summary": {
                "total_citations": len(verification_results),
                "verified_count": sum(1 for r in verification_results if r["verified"]),
                "confidence_avg": round(sum(r["confidence"] for r in verification_results) / len(verification_results), 2) if verification_results else 0
            }
        }
        
        for result in verification_results:
            cite_info = {
                "doc_id": result["doc_id"],
                "page": result["page"],
                "confidence": result["confidence"],
                "document_exists": result["document_exists"],
                "page_exists": result["page_exists"]
            }
            
            if result["verified"] and result["confidence"] > 0.7:
                provenance["verified_citations"].append(cite_info)
            elif result["document_exists"]:
                provenance["unverified_citations"].append(cite_info)
            else:
                provenance["missing_documents"].append(cite_info)
        
        return provenance
    
    def postprocess_llm_response(self, llm_response_path: Path, output_dir: Path = None):
        """Main post-processing function for a single LLM response"""
        try:
            # Load LLM response
            with open(llm_response_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            query = data.get("query", "Unknown query")
            answer_text = data.get("response", {}).get("text") or data.get("response_text") or ""
            retrieved_chunks = data.get("retrieved_chunks", [])
            
            logger.info(f"Post-processing response for: {query}")
            
            # Extract and verify citations
            citations = self.extract_citations(answer_text)
            verification_results = self.verify_citations(answer_text, retrieved_chunks)
            
            # Calculate answer quality
            quality_score = self.calculate_answer_quality(answer_text, verification_results)
            
            # Generate provenance report
            provenance_report = self.generate_provenance_report(verification_results)
            
            # Prepare structured output
            structured_output = {
                "query": query,
                "answer_text": answer_text,
                "metadata": {
                    "quality_score": quality_score,
                    "answer_length": len(answer_text),
                    "citation_count": len(citations),
                    "verified_citation_count": sum(1 for r in verification_results if r["verified"]),
                    "processing_timestamp": datetime.utcnow().isoformat() + "Z",
                    "source_llm_response": str(llm_response_path)
                },
                "citations": citations,
                "verification": verification_results,
                "provenance": provenance_report,
                "retrieval_context": {
                    "retrieved_chunk_count": len(retrieved_chunks),
                    "retrieved_documents": list(set(chunk.get("doc_id", "") for chunk in retrieved_chunks))
                }
            }
            
            # Save output
            if output_dir is None:
                output_dir = self.workspace / "structured_answers"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            output_filename = f"structured_{llm_response_path.stem}.json"
            output_path = output_dir / output_filename
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(structured_output, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Structured answer saved to: {output_path}")
            
            # Print summary
            self.print_postprocessing_summary(structured_output)
            
            return structured_output, output_path
            
        except Exception as e:
            logger.error(f"Error processing {llm_response_path}: {e}")
            return None, None
    
    def print_postprocessing_summary(self, structured_output: dict):
        """Print a clean summary of post-processing results"""
        print("\n" + "="*70)
        print("📊 POST-PROCESSING SUMMARY")
        print("="*70)
        print(f"📝 Query: {structured_output['query'][:100]}...")
        print(f"⭐ Quality Score: {structured_output['metadata']['quality_score']}/1.0")
        print(f"🔗 Citations: {structured_output['metadata']['citation_count']} total")
        print(f"✅ Verified: {structured_output['metadata']['verified_citation_count']}")
        print(f"📄 Documents: {len(structured_output['retrieval_context']['retrieved_documents'])}")
        
        # Citation details
        if structured_output['citations']:
            print("\n📋 CITATION DETAILS:")
            for i, cite in enumerate(structured_output['citations'], 1):
                verification = structured_output['verification'][i-1]
                status = "✅" if verification['verified'] else "❌"
                print(f"   {i}. {status} [{cite['doc_id']} p.{cite['page']}] "
                      f"(conf: {verification['confidence']})")
        
        print("="*70)
    
    def process_all_llm_responses(self, llm_responses_dir: Path = None):
        """Process all LLM responses in a directory"""
        if llm_responses_dir is None:
            llm_responses_dir = self.workspace / "llm_responses"
        
        if not llm_responses_dir.exists():
            logger.error(f"LLM responses directory not found: {llm_responses_dir}")
            return []
        
        json_files = list(llm_responses_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} LLM response files to process")
        
        results = []
        for json_file in json_files:
            structured_output, output_path = self.postprocess_llm_response(json_file)
            if structured_output:
                results.append({
                    "input_file": str(json_file),
                    "output_file": str(output_path),
                    "quality_score": structured_output["metadata"]["quality_score"]
                })
        
        # Generate overall report
        if results:
            self.generate_processing_report(results)
        
        return results
    
    def generate_processing_report(self, results: list):
        """Generate an overall processing report"""
        report = {
            "processing_summary": {
                "total_processed": len(results),
                "average_quality": round(sum(r["quality_score"] for r in results) / len(results), 2),
                "high_quality_count": sum(1 for r in results if r["quality_score"] > 0.7),
                "processing_timestamp": datetime.utcnow().isoformat() + "Z"
            },
            "processed_files": results
        }
        
        report_dir = self.workspace / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        report_path = report_dir / "postprocessing_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Processing report saved to: {report_path}")
        
        # Print summary
        print(f"\n📈 PROCESSING COMPLETE: {len(results)} files processed")
        print(f"   Average Quality: {report['processing_summary']['average_quality']}")
        print(f"   High Quality Answers: {report['processing_summary']['high_quality_count']}")
        print(f"   Report: {report_path}")

def main():
    ap = argparse.ArgumentParser(description="Enhanced Post-Processing for RAG System")
    ap.add_argument("--workspace", required=True, help="Path to workspace directory")
    ap.add_argument("--llm_response", help="Path to specific LLM response JSON file")
    ap.add_argument("--query", help="Process response for this query (uses hash lookup)")
    ap.add_argument("--process_all", action="store_true", help="Process all LLM responses in workspace")
    ap.add_argument("--interactive", action="store_true", help="Interactive mode to process multiple files")
    
    args = ap.parse_args()
    workspace = Path(args.workspace)
    
    # Initialize post-processor
    processor = PostProcessor(workspace)
    
    if args.llm_response:
        # Process single LLM response file
        llm_response_path = Path(args.llm_response)
        if not llm_response_path.exists():
            logger.error(f"LLM response file not found: {llm_response_path}")
            return
        
        processor.postprocess_llm_response(llm_response_path)
        
    elif args.query:
        # Process by query (find file by hash)
        query_hash = hashlib.md5(args.query.encode("utf-8")).hexdigest()
        llm_responses_dir = workspace / "llm_responses"
        
        # Look for files matching the hash pattern
        matching_files = list(llm_responses_dir.glob(f"*{query_hash}*.json"))
        if not matching_files:
            logger.error(f"No LLM response found for query: {args.query}")
            return
        
        processor.postprocess_llm_response(matching_files[0])
        
    elif args.process_all:
        # Process all LLM responses
        processor.process_all_llm_responses()
        
    elif args.interactive:
        # Interactive mode
        llm_responses_dir = workspace / "llm_responses"
        if not llm_responses_dir.exists():
            logger.error(f"LLM responses directory not found: {llm_responses_dir}")
            return
        
        json_files = list(llm_responses_dir.glob("*.json"))
        if not json_files:
            logger.error("No LLM response files found")
            return
        
        print(f"\n📁 Found {len(json_files)} LLM response files")
        print("Select files to process (comma-separated numbers, 'all', or 'quit'):")
        
        for i, file_path in enumerate(json_files, 1):
            print(f"  {i}. {file_path.name}")
        
        while True:
            try:
                choice = input("\n🎯 Your choice: ").strip()
                if choice.lower() in ['quit', 'exit', 'q']:
                    break
                elif choice.lower() == 'all':
                    processor.process_all_llm_responses()
                    break
                else:
                    # Process selected files
                    indices = [int(x.strip()) - 1 for x in choice.split(',')]
                    selected_files = [json_files[i] for i in indices if 0 <= i < len(json_files)]
                    
                    for file_path in selected_files:
                        print(f"\n🔄 Processing: {file_path.name}")
                        processor.postprocess_llm_response(file_path)
                    
                    break
            except (ValueError, IndexError):
                print("❌ Invalid selection. Please enter numbers like '1,3,5' or 'all'")
            except KeyboardInterrupt:
                print("\n👋 Exiting...")
                break
    else:
        ap.print_help()

if __name__ == "__main__":
    main()