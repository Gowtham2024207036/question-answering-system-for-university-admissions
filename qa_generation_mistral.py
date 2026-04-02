# generate_synthetic_mistral.py
import os, json, re, time, csv, hashlib
from pathlib import Path
from random import random, sample
import requests
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
import torch

# ---------- CONFIG ----------
CHUNKS_FILE = "workspace/chunks.jsonl"
OUT_ALL = "workspace/qa_mistral_all.csv"
OUT_VALID = "workspace/qa_mistral_validated.csv"
OUT_REVIEW = "workspace/qa_mistral_needs_review.csv"

# Mistral 7B endpoint - update port if different
MODEL_ENDPOINTS = {
    "mistralai/mistral-7b-instruct-v0.3": "http://127.0.0.1:1234/v1/chat/completions",
}

# Optimized settings for Mistral
MAX_PER_CHUNK = 2
SAMPLE_RATE = 0.6  # Process more chunks since model is faster
MAX_PROMPT_CHARS = 1200
SLEEP = 0.1
TIMEOUT = 45

# Verification thresholds optimized for Mistral
EXACT_MATCH = True
FUZZY_TH = 80
SEMANTIC_TH = 0.65
KEYWORD_OVERLAP_TH = 0.35

MIN_CHUNK_CHARS = 50
MAX_QA_RETRIES = 2

# Mistral-optimized prompt
PROMPT_TMPL = """[INST] You are a helpful assistant that creates question-answer pairs from text.

Generate {n} factual question-answer pairs using ONLY information from the text below.
Focus on key facts, definitions, processes, and important details.

Requirements:
- Questions must be answerable directly from the text
- Answers must be concise and factual  
- Return ONLY valid JSON format
- Include page reference in provenance

Text:
\"\"\"{chunk}\"\"\"

Return JSON format: [{{"question": "...", "answer": "...", "provenance": "DOC p.X"}}] [/INST]

JSON:"""

print("Loading verification models...")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

class MistralQAVerifier:
    def __init__(self):
        self.sbert = sbert
        
    def exact_match_score(self, answer: str, chunk_text: str) -> tuple:
        """Check for exact or near-exact matches"""
        answer_clean = re.sub(r'\s+', ' ', answer.strip().lower())
        chunk_clean = re.sub(r'\s+', ' ', chunk_text.strip().lower())
        
        # Direct containment
        if answer_clean in chunk_clean:
            return True, 1.0
        
        # Fuzzy containment for minor variations
        if len(answer_clean) > 15:
            # Check if answer is substantially contained in chunk
            words_answer = set(answer_clean.split())
            words_chunk = set(chunk_clean.split())
            overlap = len(words_answer & words_chunk) / len(words_answer)
            if overlap > 0.8:
                return True, 0.9
                
        return False, 0.0
    
    def fuzzy_match_score(self, answer: str, chunk_text: str) -> tuple:
        """Multiple fuzzy matching strategies optimized for Mistral outputs"""
        answer_clean = answer.strip()
        chunk_clean = chunk_text.strip()
        
        # Use multiple fuzzy algorithms
        token_sort = fuzz.token_sort_ratio(answer_clean, chunk_clean)
        partial = fuzz.partial_ratio(answer_clean, chunk_clean)
        token_set = fuzz.token_set_ratio(answer_clean, chunk_clean)
        
        # Weighted combination favoring partial ratio for Mistral's concise answers
        best_fuzzy = max(token_sort, partial, token_set)
        weighted_score = (partial * 0.5) + (token_set * 0.3) + (token_sort * 0.2)
        
        return best_fuzzy, weighted_score
    
    def semantic_similarity_score(self, answer: str, chunk_text: str) -> float:
        """Semantic similarity optimized for factual answers"""
        try:
            # Encode answer
            answer_embedding = self.sbert.encode([answer], convert_to_tensor=True)
            
            # Split chunk into meaningful sentences for better comparison
            sentences = []
            for sent in re.split(r'[.!?]+', chunk_text):
                sent_clean = sent.strip()
                if len(sent_clean) > 10:  # Only meaningful sentences
                    sentences.append(sent_clean)
            
            if not sentences:
                sentences = [chunk_text[:500]]
            
            # Encode chunk sentences
            chunk_embeddings = self.sbert.encode(sentences, convert_to_tensor=True)
            
            # Calculate max similarity
            similarities = util.pytorch_cos_sim(answer_embedding, chunk_embeddings)
            max_similarity = float(torch.max(similarities))
            
            return max_similarity
            
        except Exception as e:
            print(f"Semantic similarity error: {e}")
            return 0.0
    
    def keyword_overlap_score(self, answer: str, chunk_text: str) -> float:
        """Keyword overlap optimized for factual content"""
        try:
            # Enhanced stop words list
            stop_words = {
                'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
                'for', 'of', 'with', 'by', 'as', 'is', 'was', 'were', 'be', 'been',
                'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those'
            }
            
            def extract_important_words(text):
                words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
                # Filter out stop words and keep meaningful terms
                important = [word for word in words if word not in stop_words]
                return set(important)
            
            answer_keywords = extract_important_words(answer)
            chunk_keywords = extract_important_words(chunk_text)
            
            if not answer_keywords:
                return 0.0
                
            overlap = len(answer_keywords & chunk_keywords) / len(answer_keywords)
            return min(overlap, 1.0)
            
        except Exception as e:
            print(f"Keyword overlap error: {e}")
            return 0.0
    
    def comprehensive_verification(self, answer: str, chunk_text: str) -> dict:
        """Comprehensive verification optimized for Mistral outputs"""
        exact_match, exact_score = self.exact_match_score(answer, chunk_text)
        fuzzy_score, fuzzy_weighted = self.fuzzy_match_score(answer, chunk_text)
        semantic_score = self.semantic_similarity_score(answer, chunk_text)
        keyword_score = self.keyword_overlap_score(answer, chunk_text)
        
        # Mistral-optimized weights (favors exact matches and semantic similarity)
        weights = {
            'exact': 0.4 if exact_match else 0.0,
            'fuzzy': 0.25,
            'semantic': 0.25,
            'keyword': 0.1
        }
        
        scores = {
            'exact': exact_score,
            'fuzzy': fuzzy_score / 100.0,
            'semantic': semantic_score,
            'keyword': keyword_score
        }
        
        # Calculate weighted overall score
        total_weight = sum(weights.values())
        if total_weight > 0:
            overall_score = sum(scores[k] * weights[k] for k in weights) / total_weight
        else:
            overall_score = 0.0
        
        return {
            'exact_match': exact_match,
            'exact_score': exact_score,
            'fuzzy_score': fuzzy_score,
            'fuzzy_weighted': fuzzy_weighted,
            'semantic_score': semantic_score,
            'keyword_score': keyword_score,
            'overall_score': overall_score
        }

def call_mistral_with_retry(endpoint: str, prompt: str, max_retries: int = 2):
    """Mistral-optimized API call"""
    for attempt in range(max_retries):
        try:
            payload = {
                "model": "mistral-7b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,  # Low temperature for consistent JSON
                "max_tokens": 500,
                "stream": False
            }
            
            response = requests.post(endpoint, json=payload, timeout=TIMEOUT)
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 400:
                # Bad request - likely prompt issue, don't retry
                print(f"HTTP 400 - Prompt may be too long or malformed")
                return None
            else:
                print(f"HTTP {response.status_code} (attempt {attempt + 1})")
                
        except requests.exceptions.Timeout:
            print(f"Timeout (attempt {attempt + 1})")
        except Exception as e:
            print(f"Error: {type(e).__name__} (attempt {attempt + 1})")
        
        if attempt < max_retries - 1:
            time.sleep(1)  # Wait before retry
    
    return None

def extract_json_from_mistral(text: str):
    """Robust JSON extraction for Mistral outputs"""
    if not text:
        return None
    
    text = text.strip()
    
    # Mistral often returns clean JSON, try direct parsing first
    strategies = [
        # Strategy 1: Direct JSON parsing
        lambda: json.loads(text) if text.startswith('[') else None,
        # Strategy 2: Find JSON array
        lambda: text[text.find('['):text.rfind(']') + 1] if '[' in text and ']' in text else None,
        # Strategy 3: Regex for JSON array
        lambda: re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL),
    ]
    
    for strategy in strategies:
        try:
            result = strategy()
            if result:
                json_str = result.group(0) if hasattr(result, 'group') else result
                # Clean common JSON issues
                json_str = re.sub(r',\s*]', ']', json_str)  # Trailing commas
                json_str = re.sub(r',\s*}', '}', json_str)
                arr = json.loads(json_str)
                if isinstance(arr, list):
                    return arr
        except:
            continue
    
    return None

def determine_verification_status(verification_results: dict) -> tuple:
    """Verification decision optimized for Mistral"""
    exact_match = verification_results['exact_match']
    fuzzy_score = verification_results['fuzzy_score']
    semantic_score = verification_results['semantic_score']
    keyword_score = verification_results['keyword_score']
    overall_score = verification_results['overall_score']
    
    # Mistral-optimized verification rules
    if exact_match:
        return "accepted", "exact_match"
    
    if fuzzy_score >= FUZZY_TH:
        return "accepted", "fuzzy_high"
    
    if semantic_score >= SEMANTIC_TH and keyword_score >= KEYWORD_OVERLAP_TH:
        return "accepted", "semantic_keyword"
    
    if overall_score >= 0.7:
        return "accepted", "overall_high"
    
    if semantic_score >= 0.6 and fuzzy_score >= 65:
        return "accepted", "balanced"
    
    if fuzzy_score >= 70 or semantic_score >= 0.55:
        return "needs_review", "partial_evidence"
    
    return "needs_review", "low_confidence"

def generate_qa_id(question: str, answer: str) -> str:
    """Generate unique QA ID"""
    content = f"{question}_{answer}"
    return hashlib.md5(content.encode()).hexdigest()[:10]

# Initialize verifier
verifier = MistralQAVerifier()

# Ensure workspace exists
Path("workspace").mkdir(exist_ok=True)

# Check input file
if not os.path.exists(CHUNKS_FILE):
    print(f"❌ ERROR: {CHUNKS_FILE} not found!")
    print("Please create chunks.jsonl first")
    exit(1)

# Test Mistral connection
print("🔍 Testing Mistral connection...")
test_prompt = """[INST] Return JSON: [{"question": "Test", "answer": "OK", "provenance": "TEST p.1"}] [/INST] JSON:"""
test_response = call_mistral_with_retry(list(MODEL_ENDPOINTS.values())[0], test_prompt, max_retries=1)

if not test_response:
    print("❌ Mistral connection failed!")
    print("Please check:")
    print("1. LM Studio is running with Mistral 7B loaded")
    print("2. Endpoint URL is correct")
    print("3. Model is responding to simple prompts")
    exit(1)

print("✅ Mistral connection successful!")

# Process chunks
with open(OUT_ALL, "w", newline="", encoding='utf-8') as f_all, \
     open(OUT_VALID, "w", newline="", encoding='utf-8') as f_val, \
     open(OUT_REVIEW, "w", newline="", encoding='utf-8') as f_rev:
    
    fields = [
        "qa_id", "model", "question", "answer", "doc_id", "page", "chunk_id", 
        "provenance", "verify_status", "verify_method", 
        "exact_match", "fuzzy_score", "semantic_score", "keyword_score", "overall_score"
    ]
    
    w_all = csv.DictWriter(f_all, fieldnames=fields)
    w_val = csv.DictWriter(f_val, fieldnames=fields) 
    w_rev = csv.DictWriter(f_rev, fieldnames=fields)
    
    w_all.writeheader()
    w_val.writeheader()
    w_rev.writeheader()
    
    # Read and shuffle chunks for better distribution
    with open(CHUNKS_FILE, "r", encoding='utf-8') as fin:
        chunks = [json.loads(line) for line in fin if line.strip()]
    
    print(f"📁 Loaded {len(chunks)} chunks, sampling {SAMPLE_RATE*100}%")
    
    qa_count = 0
    processed_chunks = 0
    
    progress_bar = tqdm(chunks, desc="Mistral Generating QA")
    for chunk_obj in progress_bar:
        text = chunk_obj.get("text", "").strip()
        
        if len(text) < MIN_CHUNK_CHARS:
            continue
            
        if random() > SAMPLE_RATE:
            continue
            
        processed_chunks += 1
        doc = chunk_obj.get("doc_id", "unknown")
        page = chunk_obj.get("pages", [0])[0]
        chunk_id = chunk_obj.get("chunk_id", "unknown")
        prompt_chunk = text[:MAX_PROMPT_CHARS]
        
        chunk_qa_count = 0
        
        for model_key, endpoint in MODEL_ENDPOINTS.items():
            prompt = PROMPT_TMPL.format(n=MAX_PER_CHUNK, chunk=prompt_chunk)
            response = call_mistral_with_retry(endpoint, prompt, MAX_QA_RETRIES)
            
            if not response:
                continue
                
            try:
                content = response["choices"][0]["message"]["content"]
                qa_pairs = extract_json_from_mistral(content)
                
                if not qa_pairs:
                    continue
                
                for qa_obj in qa_pairs[:MAX_PER_CHUNK]:
                    question = str(qa_obj.get("question", "")).strip()
                    answer = str(qa_obj.get("answer", "")).strip()
                    provenance = qa_obj.get("provenance", f"{doc} p.{page}")
                    
                    # Quality filter
                    if (not question or not answer or 
                        len(question) < 10 or len(answer) < 5 or
                        question.count(' ') < 2):  # At least 3 words
                        continue
                    
                    qa_id = generate_qa_id(question, answer)
                    
                    # Comprehensive verification
                    verification = verifier.comprehensive_verification(answer, text)
                    status, method = determine_verification_status(verification)
                    
                    row = {
                        "qa_id": qa_id, "model": model_key, 
                        "question": question, "answer": answer,
                        "doc_id": doc, "page": page, "chunk_id": chunk_id,
                        "provenance": provenance, "verify_status": status, 
                        "verify_method": method,
                        "exact_match": verification['exact_match'],
                        "fuzzy_score": verification['fuzzy_score'],
                        "semantic_score": round(verification['semantic_score'], 3),
                        "keyword_score": round(verification['keyword_score'], 3),
                        "overall_score": round(verification['overall_score'], 3)
                    }
                    
                    w_all.writerow(row)
                    if status == "accepted":
                        w_val.writerow(row)
                    else:
                        w_rev.writerow(row)
                    
                    qa_count += 1
                    chunk_qa_count += 1
                    
            except Exception as e:
                print(f"❌ Error processing response: {e}")
                continue
                
            time.sleep(SLEEP)
        
        # Update progress
        progress_bar.set_postfix({
            'chunks': processed_chunks, 
            'QA': qa_count,
            'last': chunk_qa_count
        })

print(f"\n✅ MISTRAL GENERATION COMPLETE!")
print(f"📊 Results:")
print(f"   • Processed chunks: {processed_chunks}")
print(f"   • Total QA pairs: {qa_count}")
print(f"   • Avg QA per chunk: {qa_count/max(processed_chunks,1):.1f}")
print(f"📁 Output files:")
print(f"   • All QA: {OUT_ALL}")
print(f"   • Validated: {OUT_VALID}")
print(f"   • Needs review: {OUT_REVIEW}")