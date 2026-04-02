import os, json, re, time, csv, hashlib
from pathlib import Path
from random import random
import requests
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
import torch

# ---------- CONFIG ----------
CHUNKS_FILE = "workspace/chunks.jsonl"
OUT_ALL = "workspace/qa_final_all.csv"
OUT_VALID = "workspace/qa_final_validated.csv"
OUT_REVIEW = "workspace/qa_final_needs_review.csv"

# All working models from your test
MODEL_ENDPOINTS = {
    # "mistralai/mistral-7b-instruct-v0.3": "http://localhost:1234/v1/chat/completions",
    # "microsoft/phi-4-mini-reasoning": "http://127.0.0.1:1234/v1/chat/completions",
    "openai/gpt-oss-20b": "http://localhost:1234/v1/chat/completions",
    # "deepseek/deepseek-r1-0528-qwen3-8b": "http://127.0.0.1:1234/v1/chat/completions",
}

# Optimized settings for multiple models
MAX_PER_CHUNK = 2
SAMPLE_RATE = 0.8  # Process most chunks since we have multiple models
MAX_PROMPT_CHARS = 1500
SLEEP = 0.15  # Slightly longer sleep for multiple models
TIMEOUT = 60

# Verification thresholds
FUZZY_TH = 78
SEMANTIC_TH = 0.62
KEYWORD_TH = 0.3

MIN_CHUNK_CHARS = 50
MAX_RETRIES = 2

print("Loading verification models...")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

class MultiModelVerifier:
    def __init__(self):
        self.sbert = sbert
        
    def exact_match(self, answer: str, chunk_text: str) -> tuple:
        """Enhanced exact matching"""
        answer_clean = re.sub(r'\s+', ' ', answer.strip().lower())
        chunk_clean = re.sub(r'\s+', ' ', chunk_text.strip().lower())
        
        if answer_clean in chunk_clean:
            return True, 1.0
        
        # Check word overlap for near matches
        answer_words = set(answer_clean.split())
        chunk_words = set(chunk_clean.split())
        if len(answer_words) > 0:
            overlap = len(answer_words & chunk_words) / len(answer_words)
            if overlap > 0.85:
                return True, 0.9
                
        return False, 0.0
    
    def fuzzy_scores(self, answer: str, chunk_text: str) -> tuple:
        """Multiple fuzzy algorithms"""
        answer_clean = answer.strip()
        chunk_clean = chunk_text.strip()
        
        token_sort = fuzz.token_sort_ratio(answer_clean, chunk_clean)
        partial = fuzz.partial_ratio(answer_clean, chunk_clean)
        token_set = fuzz.token_set_ratio(answer_clean, chunk_clean)
        weighted = fuzz.WRatio(answer_clean, chunk_clean)
        
        best_fuzzy = max(token_sort, partial, token_set, weighted)
        return best_fuzzy, weighted
    
    def semantic_score(self, answer: str, chunk_text: str) -> float:
        """Semantic similarity"""
        try:
            answer_embed = self.sbert.encode([answer], convert_to_tensor=True)
            
            # Use sentences for better comparison
            sentences = [s.strip() for s in re.split(r'[.!?]+', chunk_text) if len(s.strip()) > 15]
            if not sentences:
                sentences = [chunk_text[:1000]]
            
            chunk_embeds = self.sbert.encode(sentences, convert_to_tensor=True)
            similarities = util.pytorch_cos_sim(answer_embed, chunk_embeds)
            
            return float(torch.max(similarities))
        except:
            return 0.0
    
    def keyword_overlap(self, answer: str, chunk_text: str) -> float:
        """Keyword overlap score"""
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        def get_keywords(text):
            words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
            return {w for w in words if w not in stop_words}
        
        answer_keys = get_keywords(answer)
        chunk_keys = get_keywords(chunk_text)
        
        if not answer_keys:
            return 0.0
            
        return len(answer_keys & chunk_keys) / len(answer_keys)
    
    def verify_qa(self, answer: str, chunk_text: str) -> dict:
        """Comprehensive verification"""
        exact_match, exact_score = self.exact_match(answer, chunk_text)
        fuzzy_score, fuzzy_weighted = self.fuzzy_scores(answer, chunk_text)
        semantic_score = self.semantic_score(answer, chunk_text)
        keyword_score = self.keyword_overlap(answer, chunk_text)
        
        # Calculate overall confidence
        weights = {'exact': 0.35, 'fuzzy': 0.25, 'semantic': 0.25, 'keyword': 0.15}
        scores = {
            'exact': exact_score,
            'fuzzy': fuzzy_score / 100.0,
            'semantic': semantic_score,
            'keyword': keyword_score
        }
        
        total_weight = sum(weights.values())
        overall_score = sum(scores[k] * weights[k] for k in weights) / total_weight
        
        return {
            'exact_match': exact_match,
            'fuzzy_score': fuzzy_score,
            'semantic_score': semantic_score,
            'keyword_score': keyword_score,
            'overall_score': overall_score
        }

def call_model_with_retry(endpoint: str, model_name: str, prompt: str, max_retries: int = 2):
    """Robust model calling with retries"""
    for attempt in range(max_retries):
        try:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 500,
                "stream": False
            }
            response = requests.post(endpoint, json=payload, timeout=TIMEOUT)
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 400:
                # Bad request - don't retry
                return None
            else:
                print(f"  HTTP {response.status_code} for {model_name}")
                
        except requests.exceptions.Timeout:
            print(f"  Timeout for {model_name} (attempt {attempt + 1})")
        except Exception as e:
            print(f"  Error for {model_name}: {type(e).__name__}")
        
        if attempt < max_retries - 1:
            time.sleep(1)
    
    return None

def extract_json_array(text: str):
    """Robust JSON extraction"""
    if not text:
        return None
    
    text = text.strip()
    
    # Multiple extraction strategies
    strategies = [
        lambda: text[text.find('['):text.rfind(']') + 1],
        lambda: re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL),
    ]
    
    for strategy in strategies:
        try:
            result = strategy()
            if result:
                json_str = result.group(0) if hasattr(result, 'group') else result
                json_str = re.sub(r',\s*]', ']', json_str)  # Fix trailing commas
                arr = json.loads(json_str)
                if isinstance(arr, list):
                    return arr
        except:
            continue
    
    return None

def get_verification_status(verification: dict) -> tuple:
    """Determine verification status"""
    exact = verification['exact_match']
    fuzzy = verification['fuzzy_score']
    semantic = verification['semantic_score']
    overall = verification['overall_score']
    
    if exact:
        return "accepted", "exact_match"
    if fuzzy >= FUZZY_TH:
        return "accepted", "fuzzy_high"
    if semantic >= SEMANTIC_TH:
        return "accepted", "semantic"
    if overall >= 0.7:
        return "accepted", "overall_high"
    if fuzzy >= 65 or semantic >= 0.5:
        return "needs_review", "partial"
    
    return "needs_review", "low_confidence"

def generate_qa_id(model: str, question: str, answer: str) -> str:
    """Generate unique ID"""
    return hashlib.md5(f"{model}_{question}_{answer}".encode()).hexdigest()[:10]

# Initialize
verifier = MultiModelVerifier()
Path("workspace").mkdir(exist_ok=True)

# Check input
if not os.path.exists(CHUNKS_FILE):
    print(f"❌ {CHUNKS_FILE} not found!")
    exit(1)

print("🚀 Starting multi-model QA generation...")

with open(OUT_ALL, "w", newline="", encoding='utf-8') as f_all, \
     open(OUT_VALID, "w", newline="", encoding='utf-8') as f_val, \
     open(OUT_REVIEW, "w", newline="", encoding='utf-8') as f_rev:
    
    fields = [
        "qa_id", "model", "question", "answer", "doc_id", "page", "chunk_id",
        "verify_status", "verify_method", "fuzzy_score", "semantic_score", 
        "keyword_score", "overall_score"
    ]
    
    w_all = csv.DictWriter(f_all, fieldnames=fields)
    w_val = csv.DictWriter(f_val, fieldnames=fields)
    w_rev = csv.DictWriter(f_rev, fieldnames=fields)
    
    w_all.writeheader()
    w_val.writeheader()
    w_rev.writeheader()
    
    # Load chunks
    with open(CHUNKS_FILE, "r", encoding='utf-8') as fin:
        chunks = [json.loads(line) for line in fin if line.strip()]
    
    print(f"📁 Loaded {len(chunks)} chunks")
    
    total_qa = 0
    processed_chunks = 0
    
    # Model-specific prompts
    PROMPTS = {
        "mistral-7b-instruct": """[INST] Generate {n} QA pairs from this text. Return JSON: [{{"question":"Q","answer":"A"}}]

Text: {chunk} [/INST]""",
        
        "phi-4-mini": """Create {n} question-answer pairs from this text. Return ONLY JSON.

Text: {chunk}

JSON:""",
        
        "gpt-oss-20b": """Generate {n} factual question-answer pairs from this text. Focus on key information.

Text: {chunk}

Return valid JSON:""",
        
        "deepseek-r1": """Create {n} question-answer pairs using only information from this text.

Text: {chunk}

Output JSON format:"""
    }
    
    progress_bar = tqdm(chunks, desc="Generating QA")
    for chunk_obj in progress_bar:
        text = chunk_obj.get("text", "").strip()
        
        if len(text) < MIN_CHUNK_CHARS or random() > SAMPLE_RATE:
            continue
            
        processed_chunks += 1
        doc = chunk_obj.get("doc_id", "unknown")
        page = chunk_obj.get("pages", [0])[0]
        chunk_id = chunk_obj.get("chunk_id", "unknown")
        prompt_text = text[:MAX_PROMPT_CHARS]
        
        chunk_qa_count = 0
        
        for model_name, endpoint in MODEL_ENDPOINTS.items():
            prompt_template = PROMPTS.get(model_name, PROMPTS["mistral-7b-instruct"])
            prompt = prompt_template.format(n=MAX_PER_CHUNK, chunk=prompt_text)
            
            response = call_model_with_retry(endpoint, model_name, prompt, MAX_RETRIES)
            
            if not response:
                continue
                
            try:
                content = response["choices"][0]["message"]["content"]
                qa_pairs = extract_json_array(content)
                
                if not qa_pairs:
                    continue
                
                for qa in qa_pairs[:MAX_PER_CHUNK]:
                    question = str(qa.get("question", "")).strip()
                    answer = str(qa.get("answer", "")).strip()
                    
                    if not question or not answer or len(question) < 8:
                        continue
                    
                    qa_id = generate_qa_id(model_name, question, answer)
                    verification = verifier.verify_qa(answer, text)
                    status, method = get_verification_status(verification)
                    
                    row = {
                        "qa_id": qa_id, "model": model_name,
                        "question": question, "answer": answer,
                        "doc_id": doc, "page": page, "chunk_id": chunk_id,
                        "verify_status": status, "verify_method": method,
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
                    
                    total_qa += 1
                    chunk_qa_count += 1
                    
            except Exception as e:
                continue
                
            time.sleep(SLEEP)
        
        progress_bar.set_postfix({
            'chunks': processed_chunks,
            'QA': total_qa,
            'last': chunk_qa_count
        })

print(f"\n✅ GENERATION COMPLETE!")
print(f"📊 Results:")
print(f"   • Processed chunks: {processed_chunks}")
print(f"   • Total QA pairs: {total_qa}")
print(f"   • Models used: {len(MODEL_ENDPOINTS)}")
print(f"📁 Output files:")
print(f"   • All QA: {OUT_ALL}")
print(f"   • Validated: {OUT_VALID}")
print(f"   • Needs review: {OUT_REVIEW}")