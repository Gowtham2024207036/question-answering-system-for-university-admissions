# create_test_dataset.py
import json
import argparse
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_dataset_from_existing(qa_file: str = "quality_qa_batch_00.jsonl", 
                                    output_file: str = "tnea_test_dataset.jsonl",
                                    max_samples: int = 100):
    """
    Create test dataset from your existing quality_qa_batch_00.jsonl
    """
    workspace = Path("./workspace")
    input_path = workspace / qa_file
    output_path = workspace / output_file
    
    if not input_path.exists():
        logger.error(f"❌ QA file not found: {input_path}")
        return
    
    test_dataset = []
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= max_samples:
                    break
                    
                if line.strip():
                    qa_data = json.loads(line)
                    
                    # Convert to evaluation format
                    test_item = {
                        'question': qa_data.get('question', ''),
                        'ground_truth': qa_data.get('answer', ''),
                        'source_text': qa_data.get('source_text', ''),
                        'chunk_id': qa_data.get('chunk_id', ''),
                        'doc_id': qa_data.get('doc_id', ''),
                        'pages': qa_data.get('pages', []),
                        'query_type': qa_data.get('query_type', 'general')
                    }
                    test_dataset.append(test_item)
        
        # Save test dataset
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in test_dataset:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        logger.info(f"✅ Created test dataset with {len(test_dataset)} samples")
        logger.info(f"📁 Saved to: {output_path}")
        
        # Print sample
        if test_dataset:
            print("\n📋 Sample from test dataset:")
            print(f"Question: {test_dataset[0]['question']}")
            print(f"Answer: {test_dataset[0]['ground_truth'][:100]}...")
            
    except Exception as e:
        logger.error(f"❌ Error creating test dataset: {e}")

def main():
    parser = argparse.ArgumentParser(description="Create test dataset from existing QA pairs")
    parser.add_argument("--input", default="quality_qa_batch_00.jsonl", help="Input QA file")
    parser.add_argument("--output", default="tnea_test_dataset.jsonl", help="Output test dataset file")
    parser.add_argument("--max-samples", type=int, default=100, help="Maximum samples to use")
    
    args = parser.parse_args()
    
    print("🚀 Creating Test Dataset from Existing QA Pairs")
    print("=" * 50)
    print(f"📂 Input: {args.input}")
    print(f"📄 Output: {args.output}")
    print(f"📊 Samples: {args.max_samples}")
    print("=" * 50)
    
    create_test_dataset_from_existing(
        qa_file=args.input,
        output_file=args.output,
        max_samples=args.max_samples
    )

if __name__ == "__main__":
    main()