# extract_pages.py
import os, json, argparse, traceback, re
from pathlib import Path
from datetime import datetime

def clean_text(s):
    if not s:
        return ""
    s = s.replace("\r"," ").replace("\n"," ").replace("\t"," ")
    s = re.sub(r"\s+"," ", s).strip()
    s = re.sub(r"-\s+","", s)  # join hyphenated line breaks
    return s

def extract_pages(manifest_path, out_workspace, ocr_fallback=False, overwrite=False):
    mana = json.load(open(manifest_path,"r",encoding="utf-8"))
    pages_out = Path(out_workspace)/"pages"
    pages_out.mkdir(parents=True, exist_ok=True)
    
    # detect libs
    try:
        import pdfplumber; HAVE_PDFPLUMBER=True
    except Exception:
        HAVE_PDFPLUMBER=False
    try:
        from pdf2image import convert_from_path; HAVE_PDF2IMAGE=True
    except Exception:
        HAVE_PDF2IMAGE=False
    try:
        import pytesseract; HAVE_PYTESSERACT=True
    except Exception:
        HAVE_PYTESSERACT=False

    extracted_count = 0
    skipped_count = 0

    for f in mana.get("files", []):
        pdf_path = Path(f["path"])
        doc_id = f["doc_id"]
        doc_dir = pages_out / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"📄 Extracting: {pdf_path}")
        
        # Check if this document was already extracted
        existing_pages = list(doc_dir.glob("*.json"))
        if existing_pages and not overwrite:
            print(f"   ⏩ Skipping (already exists: {len(existing_pages)} pages, use --overwrite to re-extract)")
            skipped_count += len(existing_pages)
            continue
            
        try:
            if HAVE_PDFPLUMBER:
                import pdfplumber
                with pdfplumber.open(str(pdf_path)) as pdf:
                    if overwrite and existing_pages:
                        for page_file in existing_pages:
                            page_file.unlink()
                    
                    for i, page in enumerate(pdf.pages, start=1):
                        page_file = doc_dir / f"{doc_id}_p{i}.json"
                        
                        # Skip if file exists and we're not overwriting
                        if page_file.exists() and not overwrite:
                            skipped_count += 1
                            continue
                            
                        raw_text = page.extract_text() or ""
                        text = clean_text(raw_text)
                        
                        # try table extraction
                        tables_meta = []
                        try:
                            tables = page.extract_tables() or []
                            if tables:
                                tdir = doc_dir / "tables"
                                tdir.mkdir(parents=True, exist_ok=True)
                                import csv
                                for ti, t in enumerate(tables, start=1):
                                    rows = t
                                    if rows:
                                        tbl_file = tdir / f"{doc_id}_p{i}_t{ti}.csv"
                                        with open(tbl_file,"w", newline="", encoding="utf-8") as tf:
                                            writer = csv.writer(tf)
                                            for r in rows:
                                                writer.writerow([c if c is not None else "" for c in r])
                                        tables_meta.append({"table_id":f"{doc_id}_p{i}_t{ti}", "csv": str(tbl_file), "rows": len(rows)})
                        except Exception as te:
                            tables_meta.append({"error": str(te)})
                            
                        out = {
                            "doc_id": doc_id, 
                            "page": i, 
                            "text": text, 
                            "raw_text_length": len(raw_text), 
                            "tables": tables_meta, 
                            "extracted_at": datetime.utcnow().isoformat()+"Z"
                        }
                        
                        with open(page_file, "w", encoding="utf-8") as of:
                            json.dump(out, of, indent=2, ensure_ascii=False)
                        
                        extracted_count += 1
                        print(f"   ✅ Page {i}: {len(text)} chars")
                        
            else:
                # fallback to OCR if allowed
                if ocr_fallback and HAVE_PDF2IMAGE and HAVE_PYTESSERACT:
                    from pdf2image import convert_from_path
                    import pytesseract
                    images = convert_from_path(str(pdf_path))
                    
                    # Clear existing files if overwriting
                    if overwrite and existing_pages:
                        for page_file in existing_pages:
                            page_file.unlink()
                    
                    for i, img in enumerate(images, start=1):
                        page_file = doc_dir / f"{doc_id}_p{i}.json"
                        
                        # Skip if file exists and we're not overwriting
                        if page_file.exists() and not overwrite:
                            skipped_count += 1
                            continue
                            
                        raw_text = pytesseract.image_to_string(img)
                        text = clean_text(raw_text)
                        out = {
                            "doc_id": doc_id, 
                            "page": i, 
                            "text": text, 
                            "raw_text_length": len(raw_text), 
                            "tables": [], 
                            "extracted_at": datetime.utcnow().isoformat()+"Z"
                        }
                        with open(page_file, "w", encoding="utf-8") as of:
                            json.dump(out, of, indent=2, ensure_ascii=False)
                        
                        extracted_count += 1
                else:
                    raise RuntimeError("pdfplumber not available and OCR fallback disabled or missing libs.")
                    
        except Exception as e:
            print(f"❌ FAILED extracting {pdf_path}: {traceback.format_exc()}")

    print(f"\n📊 Extraction Summary:")
    print(f"   Extracted: {extracted_count} pages")
    print(f"   Skipped: {skipped_count} pages (already exist)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing extracted pages")
    args = ap.parse_args()
    extract_pages(args.manifest, args.out, ocr_fallback=args.ocr, overwrite=args.overwrite)