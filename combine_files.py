import json
import pandas as pd
import glob
from pathlib import Path

def combine_files():
    jsonl_files = sorted(glob.glob("quality_qa_batch_*.jsonl"))
    
    if not jsonl_files:
        print("No JSONL files found!")
        return
    
    print(f"Found {len(jsonl_files)} files to combine")
    
    # Combine JSONL
    total_lines = 0
    with open("combined_quality_qa.jsonl", "w", encoding="utf-8") as outfile:
        for file in jsonl_files:
            line_count = 0
            with open(file, "r", encoding="utf-8") as infile:
                for line in infile:
                    if line.strip():
                        outfile.write(line)
                        line_count += 1
            print(f"  {file}: {line_count} lines")
            total_lines += line_count
    
    print(f"JSONL combination complete: {total_lines} total lines")
    
    # Convert to CSV
    data = []
    with open("combined_quality_qa.jsonl", "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                if line.strip():
                    data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error parsing line {i}: {e}")
    
    if data:
        df = pd.DataFrame(data)
        df.to_csv("combined_quality_qa.csv", index=False, encoding="utf-8")
        print(f"CSV conversion complete: {len(df)} records")
        print(f"Columns: {list(df.columns)}")
    else:
        print("No valid data found for CSV conversion")

if __name__ == "__main__":
    combine_files()