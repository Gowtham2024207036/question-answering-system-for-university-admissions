# qa_balanced.py
import os, json, re, time, csv, hashlib
from pathlib import Path
from random import random
import requests
from rapidfuzz import fuzz
from tqdm import tqdm

# ---------- BALANCED CONFIG ----------
CHUNKS_FILE = "workspace/chunks.jsonl"
OUT_ALL = "workspace/qa_balanced.csv"
OUT_VALID = "workspace/qa_balanced_valid.csv"

# Use 2 fastest models only
MODEL_ENDPOINTS = {
    # "microsoft/phi-4-mini-reasoning": "http://127.0.0.1:1234/v1/chat/completions",
    "mistralai/mistral-7b-instruct-v0.3": "http://localhost:1234/v1/chat/completions",
}

MAX_PER_CHUNK = 1  # Reduced from 2
SAMPLE_RATE = 0.4  # Reduced from 0.6
MAX_PROMPT_CHARS = 800
TIMEOUT = 25
SLEEP = 0.1

print("🚀 Starting BALANCED QA generation...")

class BalancedVerifier:
    def __init__(self):
        pass
        
    def verify_qa(self, answer: str, chunk_text: str) -> dict:
        """Balanced verification - 2 methods"""
        # Exact match
        exact_match = answer.lower() in chunk_text.lower()
        
        # Fuzzy match
        fuzzy_score = fuzz.partial_ratio(answer.lower(), chunk_text.lower())
        
        # Simple overall score
        if exact_match:
            overall_score = 1.0
        else:
            overall_score = fuzzy_score / 100.0
        
        return {
            'exact_match': exact_match,
            'fuzzy_score': fuzzy_score,
            'overall_score': overall_score
        }

def call_model_safe(endpoint: str, model_name: str, prompt: str):
    """Safe model call with one retry"""
    for attempt in range(2):
        try:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 200,
                "stream": False
            }
            response = requests.post(endpoint, json=payload, timeout=TIMEOUT)
            if response.status_code == 200:
                return response.json()
        except:
            if attempt == 1:
                return None
            time.sleep(1)
    return None

def extract_json_balanced(text: str):
    """Balanced JSON extraction"""
    try:
        start, end = text.find('['), text.rfind(']') + 1
        if start >= 0 and end > start:
            json_str = text[start:end]
            json_str = re.sub(r',\s*]', ']', json_str)  # Fix trailing commas
            json_str = json_str.replace("'", '"')  # Fix quotes
            return json.loads(json_str)
    except:
        return None

def get_verification_status(verification: dict) -> str:
    """Simple verification decision"""
    if verification['exact_match']:
        return "accepted"
    if verification['fuzzy_score'] >= 75:
        return "accepted"
    if verification['overall_score'] >= 0.6:
        return "accepted"
    return "review"

# Process chunks
verifier = BalancedVerifier()
Path("workspace").mkdir(exist_ok=True)

with open(OUT_ALL, "w", newline="", encoding='utf-8') as f_all, \
     open(OUT_VALID, "w", newline="", encoding='utf-8') as f_val:
    
    fields_all = ["qa_id", "model", "question", "answer", "doc_id", "status", "fuzzy_score"]
    fields_val = ["qa_id", "model", "question", "answer", "doc_id", "fuzzy_score"]
    
    w_all = csv.DictWriter(f_all, fieldnames=fields_all)
    w_val = csv.DictWriter(f_val, fieldnames=fields_val)
    
    w_all.writeheader()
    w_val.writeheader()
    
    with open(CHUNKS_FILE, "r", encoding='utf-8') as fin:
        chunks = [json.loads(line) for line in fin if line.strip()]
    
    print(f"📁 Loaded {len(chunks)} chunks")
    
    total_qa = 0
    
    for chunk_obj in tqdm(chunks, desc="Generating"):
        text = chunk_obj.get("text", "").strip()
        doc_id = chunk_obj.get("doc_id", "")
        
        if len(text) < 40 or random() > SAMPLE_RATE:
            continue
            
        for model_name, endpoint in MODEL_ENDPOINTS.items():
            prompt = f"""Create 1 QA pair from this text:

{text[:MAX_PROMPT_CHARS]}

Return JSON: [{{"question": "Q", "answer": "A"}}]"""
            
            response = call_model_safe(endpoint, model_name, prompt)
            
            if not response:
                continue
                
            try:
                content = response["choices"][0]["message"]["content"]
                qa_pairs = extract_json_balanced(content)
                
                if qa_pairs and len(qa_pairs) > 0:
                    qa = qa_pairs[0]
                    question = qa.get("question", "").strip()
                    answer = qa.get("answer", "").strip()
                    
                    if question and answer and len(question) > 5:
                        verification = verifier.verify_qa(answer, text)
                        status = get_verification_status(verification)
                        qa_id = hashlib.md5(f"{question}{answer}".encode()).hexdigest()[:10]
                        
                        row = {
                            "qa_id": qa_id, "model": model_name,
                            "question": question, "answer": answer,
                            "doc_id": doc_id, "fuzzy_score": verification['fuzzy_score']
                        }
                        
                        w_all.writerow({**row, "status": status})
                        if status == "accepted":
                            w_val.writerow(row)
                        
                        total_qa += 1
                        break  # One successful QA per chunk
                        
            except:
                pass
                
            time.sleep(SLEEP)

print(f"✅ Generated {total_qa} QA pairs -> {OUT_ALL}")
