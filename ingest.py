import os, json, hashlib, argparse
from pathlib import Path
from datetime import datetime

def md5_of_file(path, chunk_size=8192):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def probe_pdf(path, sample_pages=3, text_threshold=40):
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            n = len(pdf.pages)
            has_text = False
            pages_low_text = []
            sample_idx = list(range(min(sample_pages, n)))
            if n > sample_pages:
                sample_idx += [n//2]
            for i in sample_idx:
                page = pdf.pages[i]
                txt = page.extract_text() or ""
                if len(txt.strip()) >= text_threshold:
                    has_text = True
                else:
                    pages_low_text.append(i+1)
            return {"num_pages": n, "has_text_layer": has_text, "pages_low_text": pages_low_text}
    except Exception as e:
        # pdfplumber not available or some error: fallback to None
        return {"num_pages": None, "has_text_layer": None, "pages_low_text": []}

def ingest(input_dir, out_workspace):
    input_dir = Path(input_dir)
    out_workspace = Path(out_workspace)
    out_workspace.mkdir(parents=True, exist_ok=True)
    manifest = {"generated_at": datetime.utcnow().isoformat()+"Z", "files": []}
    for p in sorted(input_dir.iterdir()):
        if p.suffix.lower() != ".pdf":
            continue
        info = {"filename": p.name, "path": str(p), "doc_id": p.stem.replace(" ", "_")}
        try:
            info["md5"] = md5_of_file(p)
        except Exception:
            info["md5"] = None
        probe = probe_pdf(str(p))
        info.update(probe)
        manifest["files"].append(info)
    manifest_path = out_workspace / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("Manifest written to:", manifest_path)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="directory with PDFs (e.g. data/pdfs)")
    p.add_argument("--out", required=True, help="workspace dir (e.g. workspace)")
    args = p.parse_args()
    ingest(args.input, args.out)
