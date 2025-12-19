
"""
Robust Short Answer Question Analysis Framework
Based on research in Automated Short Answer Grading (ASAG)

Key Research References:
- Sentence-BERT for semantic similarity (Reimers & Gurevych, 2019)
- BERTScore for contextual embeddings (Zhang et al., 2020)
- ROUGE/BLEU for n-gram overlap (Lin, 2004; Papineni et al., 2002)
- Inter-rater reliability metrics (Cohen's Kappa, Fleiss' Kappa)
- ASAG evaluation framework (Burrows et al., 2015)
"""

import json
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Required installations:
# pip install sentence-transformers bert-score rouge-score nltk scikit-learn scipy

from sentence_transformers import SentenceTransformer, util
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import cohen_kappa_score
from scipy.stats import pearsonr, spearmanr
import nltk

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass


class ShortAnswerEvaluator:
    """
    Comprehensive evaluator for short answer questions based on NLP research.

    Implements multiple evaluation metrics:
    1. Semantic Similarity (Sentence-BERT, BERTScore)
    2. Lexical Overlap (ROUGE, BLEU, Token F1)
    3. Exact Match
    4. Statistical Measures (correlation, variance)
    """

    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize evaluator with pre-trained models.

        Args:
            model_name: Sentence-BERT model name (default: all-MiniLM-L6-v2)
        """
        print(f"Loading Sentence-BERT model: {model_name}...")
        self.sbert_model = SentenceTransformer(model_name)
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], 
            use_stemmer=True
        )
        self.smoothing = SmoothingFunction().method1

    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute semantic similarity using Sentence-BERT embeddings.

        Returns cosine similarity score [0, 1]
        """
        embeddings = self.sbert_model.encode([text1, text2])
        similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
        return similarity

    def compute_bertscore(self, candidate: str, reference: str) -> Dict[str, float]:
        """
        Compute BERTScore (Zhang et al., 2020).

        Returns: dict with precision, recall, F1
        """
        P, R, F1 = bert_score([candidate], [reference], lang='en', verbose=False)
        return {
            'precision': P.item(),
            'recall': R.item(),
            'f1': F1.item()
        }

    def compute_rouge(self, candidate: str, reference: str) -> Dict[str, Dict[str, float]]:
        """
        Compute ROUGE scores (Lin, 2004).

        Returns: dict with ROUGE-1, ROUGE-2, ROUGE-L scores
        """
        scores = self.rouge_scorer.score(reference, candidate)
        return {
            'rouge1': {
                'precision': scores['rouge1'].precision,
                'recall': scores['rouge1'].recall,
                'f1': scores['rouge1'].fmeasure
            },
            'rouge2': {
                'precision': scores['rouge2'].precision,
                'recall': scores['rouge2'].recall,
                'f1': scores['rouge2'].fmeasure
            },
            'rougeL': {
                'precision': scores['rougeL'].precision,
                'recall': scores['rougeL'].recall,
                'f1': scores['rougeL'].fmeasure
            }
        }

    def compute_bleu(self, candidate: str, reference: str) -> float:
        """
        Compute BLEU score (Papineni et al., 2002).

        Returns: BLEU score [0, 1]
        """
        try:
            ref_tokens = word_tokenize(reference.lower())
            cand_tokens = word_tokenize(candidate.lower())
            score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=self.smoothing)
            return score
        except:
            return 0.0

    def compute_token_f1(self, candidate: str, reference: str) -> Dict[str, float]:
        """
        Compute token-level precision, recall, and F1.

        Used in SQuAD and similar QA benchmarks.
        """
        try:
            ref_tokens = set(word_tokenize(reference.lower()))
            cand_tokens = set(word_tokenize(candidate.lower()))

            if len(cand_tokens) == 0:
                return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

            common = ref_tokens & cand_tokens
            precision = len(common) / len(cand_tokens) if cand_tokens else 0
            recall = len(common) / len(ref_tokens) if ref_tokens else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            return {'precision': precision, 'recall': recall, 'f1': f1}
        except:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    def compute_exact_match(self, candidate: str, reference: str) -> int:
        """
        Compute exact match (binary).

        Returns: 1 if exact match, 0 otherwise
        """
        return 1 if candidate.strip().lower() == reference.strip().lower() else 0

    def evaluate_pair(self, candidate: str, reference: str) -> Dict[str, Any]:
        """
        Comprehensive evaluation of a single candidate-reference pair.

        Returns: dict with all metrics
        """
        metrics = {
            'exact_match': self.compute_exact_match(candidate, reference),
            'semantic_similarity': self.compute_semantic_similarity(candidate, reference),
            'bleu': self.compute_bleu(candidate, reference),
        }

        # BERTScore
        bertscore = self.compute_bertscore(candidate, reference)
        metrics['bertscore_precision'] = bertscore['precision']
        metrics['bertscore_recall'] = bertscore['recall']
        metrics['bertscore_f1'] = bertscore['f1']

        # ROUGE
        rouge = self.compute_rouge(candidate, reference)
        metrics['rouge1_f1'] = rouge['rouge1']['f1']
        metrics['rouge2_f1'] = rouge['rouge2']['f1']
        metrics['rougeL_f1'] = rouge['rougeL']['f1']

        # Token F1
        token_f1 = self.compute_token_f1(candidate, reference)
        metrics['token_precision'] = token_f1['precision']
        metrics['token_recall'] = token_f1['recall']
        metrics['token_f1'] = token_f1['f1']

        return metrics


class QuestionAnalyzer:
    """
    Analyzer for aggregating results across multiple runs of a question.
    """

    def __init__(self, evaluator: ShortAnswerEvaluator):
        self.evaluator = evaluator

    def analyze_question_runs(self, question_data: List[Dict]) -> Dict[str, Any]:
        """
        Analyze all runs for a single question.

        Args:
            question_data: List of run data for one question

        Returns: Aggregated metrics and statistics
        """
        all_metrics = []

        for run in question_data:
            parsed_answer = run.get('parsed_answer', '')
            gold_answer = run.get('gold_answer', '')

            if parsed_answer and gold_answer:
                metrics = self.evaluator.evaluate_pair(parsed_answer, gold_answer)
                metrics['run_number'] = run.get('run_number', len(all_metrics) + 1)
                all_metrics.append(metrics)

        # Aggregate statistics
        if not all_metrics:
            return {}

        df = pd.DataFrame(all_metrics)

        aggregated = {
            'question_id': question_data[0].get('question_id', 'unknown'),
            'question_text': question_data[0].get('question_text', ''),
            'gold_answer': question_data[0].get('gold_answer', ''),
            'total_runs': len(all_metrics),

            # Mean metrics
            'mean_exact_match': df['exact_match'].mean(),
            'mean_semantic_similarity': df['semantic_similarity'].mean(),
            'mean_bertscore_f1': df['bertscore_f1'].mean(),
            'mean_rouge1_f1': df['rouge1_f1'].mean(),
            'mean_rougeL_f1': df['rougeL_f1'].mean(),
            'mean_token_f1': df['token_f1'].mean(),
            'mean_bleu': df['bleu'].mean(),

            # Standard deviation (consistency)
            'std_semantic_similarity': df['semantic_similarity'].std(),
            'std_bertscore_f1': df['bertscore_f1'].std(),
            'std_token_f1': df['token_f1'].std(),

            # Min/Max
            'min_semantic_similarity': df['semantic_similarity'].min(),
            'max_semantic_similarity': df['semantic_similarity'].max(),

            # Coefficient of Variation (relative variability)
            'cv_semantic_similarity': (df['semantic_similarity'].std() / df['semantic_similarity'].mean() 
                                       if df['semantic_similarity'].mean() > 0 else 0),
        }

        # Store all individual run metrics
        aggregated['all_runs_metrics'] = all_metrics

        return aggregated


class ModelAnalyzer:
    """
    Analyzer for model-level performance across all questions.
    """

    def __init__(self, evaluator: ShortAnswerEvaluator):
        self.evaluator = evaluator

    def analyze_model_performance(self, all_questions_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze overall model performance across all questions.

        Args:
            all_questions_data: List of aggregated question results

        Returns: Model-level statistics
        """
        if not all_questions_data:
            return {}

        # Flatten metrics
        metric_names = [
            'mean_exact_match', 'mean_semantic_similarity', 'mean_bertscore_f1',
            'mean_rouge1_f1', 'mean_rougeL_f1', 'mean_token_f1', 'mean_bleu'
        ]

        model_metrics = {metric: [] for metric in metric_names}

        for q_data in all_questions_data:
            for metric in metric_names:
                if metric in q_data:
                    model_metrics[metric].append(q_data[metric])

        # Overall statistics
        results = {
            'total_questions': len(all_questions_data),
            'model_overall_metrics': {}
        }

        for metric, values in model_metrics.items():
            if values:
                results['model_overall_metrics'][f'{metric}_avg'] = np.mean(values)
                results['model_overall_metrics'][f'{metric}_std'] = np.std(values)
                results['model_overall_metrics'][f'{metric}_min'] = np.min(values)
                results['model_overall_metrics'][f'{metric}_max'] = np.max(values)

        # Question-level consistency
        consistency_scores = [q.get('std_semantic_similarity', 0) for q in all_questions_data]
        results['avg_question_consistency'] = np.mean(consistency_scores)

        return results


def process_jsonl_file(file_path: str, evaluator: ShortAnswerEvaluator) -> Tuple[List, Dict]:
    """
    Process JSONL file containing multiple runs of questions.

    Args:
        file_path: Path to JSONL file
        evaluator: ShortAnswerEvaluator instance

    Returns: (list of question data, model info)
    """
    questions_dict = defaultdict(list)
    model_name = None

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                question_id = data.get('question_id', 'unknown')
                questions_dict[question_id].append(data)
                if model_name is None:
                    model_name = data.get('model', 'unknown')

    return list(questions_dict.values()), {'model_name': model_name}


def main(input_file: str, output_dir: str = './results'):
    """
    Main analysis pipeline.

    Args:
        input_file: Path to JSONL file with question runs
        output_dir: Directory to save results
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("SHORT ANSWER QUESTION ANALYSIS FRAMEWORK")
    print("=" * 80)
    print()

    # Initialize evaluator
    evaluator = ShortAnswerEvaluator()
    question_analyzer = QuestionAnalyzer(evaluator)
    model_analyzer = ModelAnalyzer(evaluator)

    # Process input file
    print(f"Processing input file: {input_file}")
    questions_data, model_info = process_jsonl_file(input_file, evaluator)
    print(f"Found {len(questions_data)} unique questions")
    print()

    # Analyze each question
    print("Analyzing individual questions...")
    all_question_results = []

    for i, q_data in enumerate(questions_data, 1):
        print(f"  Question {i}/{len(questions_data)}: {q_data[0].get('question_id', 'unknown')}")
        result = question_analyzer.analyze_question_runs(q_data)
        all_question_results.append(result)

    print()

    # Analyze model overall
    print("Analyzing model overall performance...")
    model_results = model_analyzer.analyze_model_performance(all_question_results)
    model_results.update(model_info)

    # Save results
    print()
    print("Saving results...")

    # 1. Detailed question-level results
    question_results_file = os.path.join(output_dir, 'question_level_analysis.csv')
    df_questions = pd.DataFrame([
        {k: v for k, v in q.items() if k != 'all_runs_metrics'}
        for q in all_question_results
    ])
    df_questions.to_csv(question_results_file, index=False)
    print(f"  ✓ Question-level analysis: {question_results_file}")

    # 2. Individual run details
    runs_details_file = os.path.join(output_dir, 'individual_runs_details.csv')
    all_runs = []
    for q in all_question_results:
        for run in q.get('all_runs_metrics', []):
            run['question_id'] = q['question_id']
            all_runs.append(run)
    df_runs = pd.DataFrame(all_runs)
    df_runs.to_csv(runs_details_file, index=False)
    print(f"  ✓ Individual runs details: {runs_details_file}")

    # 3. Model overall summary
    model_summary_file = os.path.join(output_dir, 'model_overall_summary.json')
    with open(model_summary_file, 'w', encoding='utf-8') as f:
        json.dump(model_results, f, indent=2)
    print(f"  ✓ Model summary: {model_summary_file}")

    # 4. Comprehensive report
    report_file = os.path.join(output_dir, 'analysis_report.txt')
    generate_report(all_question_results, model_results, report_file)
    print(f"  ✓ Analysis report: {report_file}")

    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    return all_question_results, model_results


def generate_report(question_results: List[Dict], model_results: Dict, output_file: str):
    """Generate human-readable analysis report."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("SHORT ANSWER QUESTION ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")

        # Model info
        f.write(f"Model: {model_results.get('model_name', 'Unknown')}\n")
        f.write(f"Total Questions: {model_results.get('total_questions', 0)}\n")
        f.write("\n")

        # Overall metrics
        f.write("MODEL OVERALL PERFORMANCE\n")
        f.write("-" * 80 + "\n")
        metrics = model_results.get('model_overall_metrics', {})

        key_metrics = [
            ('mean_semantic_similarity_avg', 'Semantic Similarity'),
            ('mean_bertscore_f1_avg', 'BERTScore F1'),
            ('mean_rouge1_f1_avg', 'ROUGE-1 F1'),
            ('mean_token_f1_avg', 'Token F1'),
            ('mean_exact_match_avg', 'Exact Match Rate'),
        ]

        for key, label in key_metrics:
            if key in metrics:
                f.write(f"  {label:.<50} {metrics[key]:.4f}\n")

        f.write(f"\n  Average Question Consistency (std): {model_results.get('avg_question_consistency', 0):.4f}\n")
        f.write("\n\n")

        # Top and bottom questions
        f.write("TOP 5 BEST PERFORMING QUESTIONS (by Semantic Similarity)\n")
        f.write("-" * 80 + "\n")
        sorted_questions = sorted(question_results, 
                                  key=lambda x: x.get('mean_semantic_similarity', 0), 
                                  reverse=True)

        for i, q in enumerate(sorted_questions[:5], 1):
            f.write(f"\n{i}. {q.get('question_id', 'unknown')}\n")
            f.write(f"   Question: {q.get('question_text', '')[:100]}...\n")
            f.write(f"   Semantic Similarity: {q.get('mean_semantic_similarity', 0):.4f}\n")
            f.write(f"   BERTScore F1: {q.get('mean_bertscore_f1', 0):.4f}\n")

        f.write("\n\n")
        f.write("BOTTOM 5 WORST PERFORMING QUESTIONS (by Semantic Similarity)\n")
        f.write("-" * 80 + "\n")

        for i, q in enumerate(sorted_questions[-5:], 1):
            f.write(f"\n{i}. {q.get('question_id', 'unknown')}\n")
            f.write(f"   Question: {q.get('question_text', '')[:100]}...\n")
            f.write(f"   Semantic Similarity: {q.get('mean_semantic_similarity', 0):.4f}\n")
            f.write(f"   BERTScore F1: {q.get('mean_bertscore_f1', 0):.4f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")


# Example usage documentation
if __name__ == "__main__":
    print(__doc__)
    print("\n\nEXAMPLE USAGE:")
    print("=" * 80)
    print("""
# Basic usage:
from short_answer_analyzer import main

results_per_question, model_results = main(
    input_file='your_data.jsonl',
    output_dir='./analysis_results'
)

# Expected JSONL format:
# Each line should be a JSON object with:
# {
#   "question_id": "q_001",
#   "question_text": "What is...",
#   "gold_answer": "The correct answer",
#   "parsed_answer": "Model's answer",
#   "run_number": 1,
#   "model": "model_name",
#   ... other fields ...
# }
    """)
    print("=" * 80)
