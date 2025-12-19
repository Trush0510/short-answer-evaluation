#!/usr/bin/env python3
"""
Example: Using Short Answer Analyzer with Your Data Format

This script demonstrates how to process your JSONL data and run analysis.
"""

import json
from short_answer_analyzer import main, ShortAnswerEvaluator, QuestionAnalyzer, ModelAnalyzer

# Example 1: Basic usage with your JSONL file
print("="*80)
print("EXAMPLE 1: Analyze a single JSONL file")
print("="*80)

# Simply call main() with your file path
question_results, model_results = main(
    input_file='your_model_responses.jsonl',
    output_dir='./results'
)

print(f"\nAnalyzed {len(question_results)} questions")
print(f"Model: {model_results['model_name']}")
print(f"Average Semantic Similarity: {model_results['model_overall_metrics']['mean_semantic_similarity_avg']:.4f}")


# Example 2: Process multiple models and compare
print("\n" + "="*80)
print("EXAMPLE 2: Compare multiple models")
print("="*80)

models_to_analyze = [
    'model1_responses.jsonl',
    'model2_responses.jsonl',
    'model3_responses.jsonl'
]

comparison_results = {}

for model_file in models_to_analyze:
    _, model_res = main(
        input_file=model_file,
        output_dir=f'./results/{model_file.replace(".jsonl", "")}'
    )
    comparison_results[model_res['model_name']] = model_res

# Print comparison
import pandas as pd

comparison_df = pd.DataFrame({
    model: {
        'Semantic Similarity': results['model_overall_metrics']['mean_semantic_similarity_avg'],
        'BERTScore F1': results['model_overall_metrics']['mean_bertscore_f1_avg'],
        'ROUGE-1 F1': results['model_overall_metrics']['mean_rouge1_f1_avg'],
        'Token F1': results['model_overall_metrics']['mean_token_f1_avg'],
        'Exact Match': results['model_overall_metrics']['mean_exact_match_avg'],
    }
    for model, results in comparison_results.items()
}).T

print("\nMODEL COMPARISON:")
print(comparison_df.to_string())
comparison_df.to_csv('./results/model_comparison.csv')


# Example 3: Custom analysis for specific questions
print("\n" + "="*80)
print("EXAMPLE 3: Detailed analysis for a specific question")
print("="*80)

# Read your JSONL file
with open('your_model_responses.jsonl', 'r') as f:
    data = [json.loads(line) for line in f if line.strip()]

# Filter for a specific question
question_id = 'q_003_North'
question_runs = [d for d in data if d['question_id'] == question_id]

print(f"\nAnalyzing question: {question_id}")
print(f"Total runs: {len(question_runs)}")
print(f"Question text: {question_runs[0]['question_text']}")
print(f"Gold answer: {question_runs[0]['gold_answer']}")

# Analyze this question
evaluator = ShortAnswerEvaluator()
analyzer = QuestionAnalyzer(evaluator)
result = analyzer.analyze_question_runs(question_runs)

print(f"\nResults:")
print(f"  Mean Semantic Similarity: {result['mean_semantic_similarity']:.4f}")
print(f"  Std Dev (consistency): {result['std_semantic_similarity']:.4f}")
print(f"  Mean BERTScore F1: {result['mean_bertscore_f1']:.4f}")
print(f"  Exact Match Rate: {result['mean_exact_match']:.2%}")

# Show sample responses
print(f"\nSample responses (first 3 runs):")
for i, run in enumerate(question_runs[:3], 1):
    print(f"\n  Run {i}: {run['parsed_answer']}")
    metrics = result['all_runs_metrics'][i-1]
    print(f"    Semantic Sim: {metrics['semantic_similarity']:.4f}")
    print(f"    BERTScore F1: {metrics['bertscore_f1']:.4f}")


# Example 4: Analyze consistency across runs
print("\n" + "="*80)
print("EXAMPLE 4: Consistency analysis")
print("="*80)

consistency_data = []
for q_result in question_results:
    consistency_data.append({
        'question_id': q_result['question_id'],
        'mean_score': q_result['mean_semantic_similarity'],
        'std_dev': q_result['std_semantic_similarity'],
        'coefficient_of_variation': q_result['cv_semantic_similarity'],
        'min_score': q_result['min_semantic_similarity'],
        'max_score': q_result['max_semantic_similarity'],
        'range': q_result['max_semantic_similarity'] - q_result['min_semantic_similarity']
    })

consistency_df = pd.DataFrame(consistency_data)
consistency_df = consistency_df.sort_values('std_dev', ascending=False)

print("\nMost inconsistent questions (highest std dev):")
print(consistency_df.head(5).to_string(index=False))

print("\nMost consistent questions (lowest std dev):")
print(consistency_df.tail(5).to_string(index=False))

consistency_df.to_csv('./results/consistency_analysis.csv', index=False)


print("\n" + "="*80)
print("ANALYSIS COMPLETE - All results saved to ./results/")
print("="*80)
