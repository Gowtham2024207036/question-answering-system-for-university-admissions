import os, json, argparse, re
from pathlib import Path

def normalize_text(s):
    if not s: return ""
    s = s.replace("\r", " ").replace("\t", " ")
    s = re.sub(r"\s+\n\s+", "\n", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    return s

def chunk_pages(pages_dir, out_chunks, target_words=450, overlap=150):
    pages_dir = Path(pages_dir)
    out_chunks = Path(out_chunks)
    out_chunks.parent.mkdir(parents=True, exist_ok=True)
    
    # Clear the output file
    with open(out_chunks, "w", encoding="utf-8") as f:
        pass
    
    all_chunks = []
    processed_files = 0
    
    for pf in sorted(pages_dir.rglob("*.json")):
        try:
            j = json.load(open(pf, "r", encoding="utf-8"))
            text = normalize_text(j.get("text", "") or "")
            words = text.split()
            
            doc_id = j['doc_id']
            page_num = j['page']
            
            if len(words) == 0:
                # Empty text chunk
                rec = {
                    "chunk_id": f"{doc_id}_p{page_num}_c1",
                    "doc_id": doc_id,
                    "pages": [page_num],
                    "text": "",
                    "start_word": 0,
                    "end_word": 0
                }
                all_chunks.append(rec)
                continue
            
            if len(words) <= target_words:
                rec = {
                    "chunk_id": f"{doc_id}_p{page_num}_c1",
                    "doc_id": doc_id,
                    "pages": [page_num],
                    "text": text,
                    "start_word": 0,
                    "end_word": len(words)
                }
                all_chunks.append(rec)
                continue
            
            # For longer texts: chunk with overlap
            chunk_num = 1
            start = 0
            
            while start < len(words):
                end = min(start + target_words, len(words))
                chunk_words = words[start:end]
                text_chunk = " ".join(chunk_words)
                
                rec = {
                    "chunk_id": f"{doc_id}_p{page_num}_c{chunk_num}",
                    "doc_id": doc_id,
                    "pages": [page_num],
                    "text": text_chunk,
                    "start_word": start,
                    "end_word": end
                }
                all_chunks.append(rec)
                
                # Break if we've reached the end
                if end == len(words):
                    break
                
                # Move to next chunk with overlap
                start = end - overlap
                chunk_num += 1
                
                # Safety check to prevent infinite loops
                if start < 0:
                    start = 0
                if chunk_num > 1000:  # Extreme safety limit
                    break
            
            processed_files += 1
            
        except Exception as e:
            print(f"Error processing {pf}: {e}")
            continue
    
    # Write all chunks
    with open(out_chunks, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    
    print(f"Processed {processed_files} page files")
    print(f"Wrote {len(all_chunks)} chunks to {out_chunks}")
    
    # Print summary
    docs = set(chunk['doc_id'] for chunk in all_chunks)
    print(f"Documents processed: {len(docs)}")
    print(f"Average chunks per document: {len(all_chunks)/len(docs):.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target_words", type=int, default=450)
    ap.add_argument("--overlap", type=int, default=150)
    args = ap.parse_args()
    
    if Path(args.out).exists():
        os.remove(args.out)
    
    chunk_pages(args.pages, args.out, target_words=args.target_words, overlap=args.overlap)