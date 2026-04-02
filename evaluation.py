# tnea_comprehensive_evaluation.py
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
import logging
from rapidfuzz import fuzz
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Your model configuration
TNEA_MODELS = {
    "Phi-4-Mini-Reasoning": {
        "name": "microsoft/phi-4-mini-reasoning",
        "endpoint": "http://127.0.0.1:1234/v1/chat/completions"
    },
    "Mistral-7B-Instruct": {
        "name": "mistralai/mistral-7b-instruct-v0.3", 
        "endpoint": "http://127.0.0.1:1234/v1/chat/completions"
    },
    "GPT-OSS-20B": {
        "name": "openai/gpt-oss-20b",
        "endpoint": "http://127.0.0.1:1234/v1/chat/completions"
    }
}

class ComprehensiveTNEAEvaluator:
    def __init__(self, test_dataset_path: str):
        self.test_data = self.load_test_data(test_dataset_path)
        self.results = {}
    
    def load_test_data(self, path: str) -> List[Dict]:
        """Load test dataset"""
        data = []
        try:
            with open(Path("./workspace") / path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            logger.info(f"✅ Loaded {len(data)} test samples")
        except Exception as e:
            logger.error(f"❌ Failed to load test data: {e}")
        return data
    
    def evaluate_all_models(self, num_samples: int = 50):
        """Evaluate all models on the test dataset with all metrics"""
        eval_data = self.test_data[:num_samples]
        
        for model_name, model_config in TNEA_MODELS.items():
            logger.info(f"🧪 Evaluating {model_name}...")
            
            metrics, detailed_results = self.evaluate_model_comprehensive(model_config, eval_data)
            self.results[model_name] = metrics
            
            logger.info(f"✅ {model_name} - EM: {metrics['exact_match']:.3f}, F1: {metrics['f1_score']:.3f}")
            logger.info(f"   Hallucination: {metrics['hallucination_rate']:.3f}, Citation: {metrics['citation_precision']:.3f}")
        
        return self.results
    
    def evaluate_model_comprehensive(self, model_config: Dict, test_data: List[Dict]) -> Tuple[Dict, List[Dict]]:
        """Evaluate a single model with all metrics"""
        predictions = []
        latencies = []
        all_context_similarities = []
        detailed_results = []
        
        for item in test_data:
            start_time = time.time()
            
            # Call the model with context
            response, context_similarity = self.call_model_with_context(model_config, item)
            
            latency = time.time() - start_time
            latencies.append(latency)
            predictions.append(response)
            all_context_similarities.append(context_similarity)
            
            # Store detailed results for analysis
            detailed_results.append({
                'question': item['question'],
                'ground_truth': item['ground_truth'],
                'prediction': response,
                'context_similarity': context_similarity,
                'source_text': item.get('source_text', '')[:200],
                'latency': latency
            })
        
        ground_truths = [item['ground_truth'] for item in test_data]
        source_texts = [item.get('source_text', '') for item in test_data]
        
        # Calculate all metrics
        metrics = {
            'exact_match': self.calculate_exact_match(predictions, ground_truths),
            'f1_score': self.calculate_f1_score(predictions, ground_truths),
            'recall@3': self.calculate_recall_at_k(predictions, source_texts, ground_truths, k=3),
            'recall@5': self.calculate_recall_at_k(predictions, source_texts, ground_truths, k=5),
            'citation_precision': self.calculate_citation_precision(predictions, source_texts),
            'hallucination_rate': self.calculate_hallucination_rate(predictions, source_texts),
            'context_similarity': np.mean(all_context_similarities),
            'mean_latency': np.mean(latencies),
            'throughput': len(test_data) / sum(latencies),
            'total_questions': len(test_data)
        }
        
        return metrics, detailed_results
    
    def call_model_with_context(self, model_config: Dict, item: Dict) -> Tuple[str, float]:
        """Call model and calculate context similarity"""
        question = item['question']
        source_text = item.get('source_text', '')
        
        try:
            response = requests.post(
                model_config['endpoint'],
                json={
                    "model": model_config['name'],
                    "messages": [
                        {
                            "role": "system", 
                            "content": f"""You are a TNEA counseling expert. Answer the question based on the context provided.

Context: {source_text[:1500]}

Instructions:
1. Answer ONLY based on the context provided
2. If the context doesn't contain the answer, say "I cannot answer based on the provided context"
3. Be concise and accurate
4. Focus on TNEA-specific information"""
                        },
                        {
                            "role": "user", 
                            "content": f"Question: {question}"
                        }
                    ],
                    "temperature": 0.1,
                    "max_tokens": 300
                },
                timeout=60
            )
            
            if response.status_code == 200:
                answer = response.json()['choices'][0]['message']['content']
                
                # Calculate context similarity
                similarity = self.calculate_context_similarity(answer, source_text)
                
                return answer, similarity
            else:
                return f"Error: API returned {response.status_code}", 0.0
                
        except Exception as e:
            return f"Error: {str(e)}", 0.0
    
    def calculate_context_similarity(self, answer: str, context: str) -> float:
        """Calculate similarity between answer and context"""
        if not answer or not context:
            return 0.0
        
        # Use fuzzy matching to calculate similarity
        return fuzz.partial_ratio(answer.lower(), context.lower()) / 100.0
    
    def calculate_exact_match(self, predictions: List[str], ground_truths: List[str]) -> float:
        """Calculate Exact Match - Strict string equality"""
        matches = 0
        for pred, truth in zip(predictions, ground_truths):
            # Normalize strings
            pred_norm = re.sub(r'\s+', ' ', pred.strip().lower())
            truth_norm = re.sub(r'\s+', ' ', truth.strip().lower())
            
            if pred_norm == truth_norm:
                matches += 1
        return matches / len(predictions)
    
    def calculate_f1_score(self, predictions: List[str], ground_truths: List[str]) -> float:
        """Calculate F1 Score - Harmonic mean of precision and recall"""
        f1_scores = []
        for pred, truth in zip(predictions, ground_truths):
            pred_tokens = set(re.findall(r'\w+', pred.lower()))
            truth_tokens = set(re.findall(r'\w+', truth.lower()))
            
            if not pred_tokens and not truth_tokens:
                f1_scores.append(1.0)
                continue
                
            common_tokens = pred_tokens & truth_tokens
            
            precision = len(common_tokens) / len(pred_tokens) if pred_tokens else 0
            recall = len(common_tokens) / len(truth_tokens) if truth_tokens else 0
            
            if precision + recall == 0:
                f1_scores.append(0.0)
            else:
                f1_scores.append(2 * precision * recall / (precision + recall))
        
        return np.mean(f1_scores)
    
    def calculate_recall_at_k(self, predictions: List[str], contexts: List[str], 
                            ground_truths: List[str], k: int = 5) -> float:
        """
        Recall@K - Whether key information from ground truth appears in prediction
        Simplified version for QA evaluation
        """
        recalls = []
        for pred, context, truth in zip(predictions, contexts, ground_truths):
            # Extract key phrases from ground truth (first 2 sentences or key terms)
            truth_sentences = re.split(r'[.!?]', truth)
            key_phrases = [s.strip().lower() for s in truth_sentences[:2] if len(s.strip()) > 10]
            
            if not key_phrases:
                recalls.append(0.0)
                continue
            
            # Check if key phrases appear in prediction
            found_phrases = 0
            for phrase in key_phrases:
                if phrase in pred.lower() and len(phrase) > 15:  # Only meaningful phrases
                    found_phrases += 1
            
            recalls.append(found_phrases / len(key_phrases))
        
        return np.mean(recalls)
    
    def calculate_citation_precision(self, predictions: List[str], contexts: List[str]) -> float:
        """
        Citation Precision - How well the answer is grounded in the context
        """
        precision_scores = []
        for pred, context in zip(predictions, contexts):
            if not pred or not context:
                precision_scores.append(0.0)
                continue
            
            # Split prediction into sentences
            pred_sentences = [s.strip() for s in re.split(r'[.!?]', pred) if len(s.strip()) > 15]
            
            if not pred_sentences:
                precision_scores.append(0.0)
                continue
            
            # Check how many sentences are supported by context
            supported_sentences = 0
            for sentence in pred_sentences:
                # Check if sentence has substantial overlap with context
                if fuzz.partial_ratio(sentence.lower(), context.lower()) > 60:
                    supported_sentences += 1
            
            precision_scores.append(supported_sentences / len(pred_sentences))
        
        return np.mean(precision_scores)
    
    def calculate_hallucination_rate(self, predictions: List[str], contexts: List[str]) -> float:
        """
        Hallucination Rate - Proportion of unsupported information in answers
        """
        hallucination_scores = []
        for pred, context in zip(predictions, contexts):
            if not pred:
                hallucination_scores.append(0.0)
                continue
            
            pred_sentences = [s.strip() for s in re.split(r'[.!?]', pred) if len(s.strip()) > 20]
            
            if not pred_sentences:
                hallucination_scores.append(0.0)
                continue
            
            # Count sentences that are NOT supported by context
            unsupported_sentences = 0
            for sentence in pred_sentences:
                # Skip generic sentences
                if self.is_generic_sentence(sentence):
                    continue
                    
                # Check if sentence is supported by context
                if fuzz.partial_ratio(sentence.lower(), context.lower()) < 40:
                    unsupported_sentences += 1
            
            hallucination_scores.append(unsupported_sentences / len(pred_sentences))
        
        return np.mean(hallucination_scores)
    
    def is_generic_sentence(self, sentence: str) -> bool:
        """Check if sentence is too generic to evaluate"""
        generic_phrases = [
            'based on the context', 'according to the information', 
            'the document states', 'as mentioned', 'i cannot answer',
            'the context provided', 'based on the provided'
        ]
        
        sentence_lower = sentence.lower()
        return any(phrase in sentence_lower for phrase in generic_phrases)
    
    def generate_comprehensive_results(self):
        """Generate comprehensive results with all metrics"""
        if not self.results:
            logger.error("No results to generate. Run evaluation first.")
            return
        
        df = pd.DataFrame(self.results).T
        
        # Create comprehensive visualizations
        self.create_comprehensive_visualizations(df)
        
        # Save detailed results
        self.save_detailed_results(df)
        
        # Generate analysis report
        self.generate_analysis_report(df)
        
        return df
    
    def create_comprehensive_visualizations(self, df: pd.DataFrame):
        """Create comprehensive plots for all metrics"""
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("Set2")
        
        # 1. Main accuracy metrics
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        accuracy_metrics = ['exact_match', 'f1_score', 'citation_precision', 'hallucination_rate']
        titles = ['Exact Match', 'F1 Score', 'Citation Precision', 'Hallucination Rate']
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        
        for i, (metric, title) in enumerate(zip(accuracy_metrics, titles)):
            df[metric].plot(kind='bar', ax=[ax1, ax2, ax3, ax4][i], 
                           color=colors[i], alpha=0.8, edgecolor='black')
            [ax1, ax2, ax3, ax4][i].set_title(f'{title}', fontsize=14, fontweight='bold')
            [ax1, ax2, ax3, ax4][i].set_ylabel('Score', fontsize=12)
            [ax1, ax2, ax3, ax4][i].set_ylim(0, 1)
            [ax1, ax2, ax3, ax4][i].tick_params(axis='x', rotation=45)
            [ax1, ax2, ax3, ax4][i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for j, v in enumerate(df[metric]):
                [ax1, ax2, ax3, ax4][i].text(j, v + 0.02, f'{v:.3f}', 
                                            ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('workspace/tnea_comprehensive_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Recall@K comparison
        plt.figure(figsize=(10, 6))
        recall_metrics = ['recall@3', 'recall@5']
        x = np.arange(len(df.index))
        width = 0.35
        
        for i, metric in enumerate(recall_metrics):
            plt.bar(x + i*width, df[metric], width, label=metric, alpha=0.8)
        
        plt.xlabel('Models')
        plt.ylabel('Recall Score')
        plt.title('Recall@K Comparison Across Models')
        plt.xticks(x + width/2, df.index, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('workspace/tnea_recall_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Performance vs Hallucination trade-off
        plt.figure(figsize=(10, 6))
        for model in df.index:
            plt.scatter(df.loc[model, 'f1_score'], 
                       1 - df.loc[model, 'hallucination_rate'],  # Invert for "factual accuracy"
                       s=200, label=model, alpha=0.7)
            plt.annotate(model, 
                        (df.loc[model, 'f1_score'], 1 - df.loc[model, 'hallucination_rate']),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=11, fontweight='bold', alpha=0.8)
        
        plt.xlabel('F1 Score (Accuracy)')
        plt.ylabel('Factual Accuracy (1 - Hallucination Rate)')
        plt.title('TNEA RAG: Accuracy vs Factual Consistency')
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.savefig('workspace/tnea_accuracy_vs_factual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("✅ Generated comprehensive visualizations")
    
    def save_detailed_results(self, df: pd.DataFrame):
        """Save detailed results to files"""
        # Save as CSV
        df.to_csv('workspace/tnea_comprehensive_results.csv')
        
        # Save as JSON with additional metadata
        results_with_metadata = {
            'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_questions': len(self.test_data),
            'models_evaluated': list(self.results.keys()),
            'results': self.results
        }
        
        with open('workspace/tnea_comprehensive_results.json', 'w') as f:
            json.dump(results_with_metadata, f, indent=2)
        
        # Generate LaTeX table for thesis
        latex_table = df.round(3).to_latex(
            caption="Comprehensive Evaluation of TNEA RAG System: Performance Metrics Across Language Models",
            label="tab:tnea_comprehensive_results",
            position='h!',
            column_format='l' + 'r' * len(df.columns)
        )
        
        with open('workspace/tnea_comprehensive_table.tex', 'w') as f:
            f.write(latex_table)
        
        logger.info("✅ Saved comprehensive results to files")
    
    def generate_analysis_report(self, df: pd.DataFrame):
        """Generate detailed analysis report"""
        report = {
            'summary': {
                'best_f1_model': df['f1_score'].idxmax(),
                'best_f1_score': float(df['f1_score'].max()),
                'lowest_hallucination_model': df['hallucination_rate'].idxmin(),
                'lowest_hallucination_rate': float(df['hallucination_rate'].min()),
                'fastest_model': df['mean_latency'].idxmin(),
                'fastest_latency': float(df['mean_latency'].min()),
                'best_citation_model': df['citation_precision'].idxmax(),
                'best_citation_score': float(df['citation_precision'].max())
            },
            'key_insights': [],
            'recommendations': []
        }
        
        # Generate insights
        if df['f1_score'].max() > 0.7:
            report['key_insights'].append("All models demonstrate strong comprehension of TNEA content")
        else:
            report['key_insights'].append("Models show moderate performance, indicating room for improvement in TNEA understanding")
        
        if df['hallucination_rate'].mean() < 0.2:
            report['key_insights'].append("Low hallucination rates indicate good factual grounding")
        else:
            report['key_insights'].append("Higher hallucination rates suggest need for better context utilization")
        
        # Generate recommendations
        best_overall = df['f1_score'].idxmax()
        report['recommendations'].append(f"Primary recommendation: Use {best_overall} for TNEA QA tasks due to balanced performance")
        
        if df.loc[best_overall, 'hallucination_rate'] > 0.15:
            report['recommendations'].append("Consider implementing additional fact-checking mechanisms")
        
        # Save report
        with open('workspace/tnea_analysis_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print executive summary
        print("\n" + "="*70)
        print("🎯 TNEA COMPREHENSIVE EVALUATION - EXECUTIVE SUMMARY")
        print("="*70)
        print(f"🏆 Best Overall (F1): {report['summary']['best_f1_model']} ({report['summary']['best_f1_score']:.3f})")
        print(f"📊 Most Factual: {report['summary']['lowest_hallucination_model']} ({1-report['summary']['lowest_hallucination_rate']:.3f} factual)")
        print(f"⚡ Fastest: {report['summary']['fastest_model']} ({report['summary']['fastest_latency']:.2f}s)")
        print(f"🔗 Best Citations: {report['summary']['best_citation_model']} ({report['summary']['best_citation_score']:.3f})")
        print("="*70)
        print("💡 Key Insights:")
        for insight in report['key_insights']:
            print(f"   • {insight}")
        print("📋 Recommendations:")
        for rec in report['recommendations']:
            print(f"   • {rec}")
        print("="*70)

def main():
    """Run comprehensive TNEA evaluation"""
    print("🚀 TNEA RAG System - Comprehensive Evaluation with All Metrics")
    print("=" * 60)
    print("📋 Evaluating Models:")
    for model in TNEA_MODELS.keys():
        print(f"   • {model}")
    print("\n📊 Metrics Being Calculated:")
    print("   • Exact Match (EM)")
    print("   • F1 Score") 
    print("   • Recall@K (K=3,5)")
    print("   • Citation Precision")
    print("   • Hallucination Rate")
    print("   • Context Similarity")
    print("   • Response Latency")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = ComprehensiveTNEAEvaluator("tnea_test_dataset.jsonl")
    
    # Run comprehensive evaluation
    results = evaluator.evaluate_all_models(num_samples=30)
    
    # Generate comprehensive results
    df = evaluator.generate_comprehensive_results()
    
    print("\n✅ Comprehensive evaluation completed successfully!")
    print("📁 Generated Files:")
    print("   - tnea_comprehensive_metrics.png (4-metric comparison)")
    print("   - tnea_recall_comparison.png (Recall@K analysis)")
    print("   - tnea_accuracy_vs_factual.png (Trade-off analysis)")
    print("   - tnea_comprehensive_results.csv (Raw data)")
    print("   - tnea_comprehensive_table.tex (LaTeX for thesis)")
    print("   - tnea_analysis_report.json (Detailed analysis)")

if __name__ == "__main__":
    main()