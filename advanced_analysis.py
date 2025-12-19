#!/usr/bin/env python3
"""
Advanced Analysis Module

Provides additional analysis capabilities:
- Inter-rater reliability metrics
- Statistical significance tests
- Visualization functions
- Cross-question pattern analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from typing import List, Dict, Any
import json


def compute_inter_model_agreement(model_responses: Dict[str, List[str]], 
                                   threshold: float = 0.8) -> Dict[str, float]:
    """
    Compute inter-model agreement using Cohen's Kappa.

    Args:
        model_responses: Dict mapping model_name -> list of binary classifications
        threshold: Threshold for converting similarity to binary (default: 0.8)

    Returns: Dict with kappa scores for each model pair
    """
    from itertools import combinations

    kappa_scores = {}
    models = list(model_responses.keys())

    for model1, model2 in combinations(models, 2):
        responses1 = model_responses[model1]
        responses2 = model_responses[model2]

        if len(responses1) == len(responses2):
            kappa = cohen_kappa_score(responses1, responses2)
            kappa_scores[f'{model1}_vs_{model2}'] = kappa

    return kappa_scores


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """
    Calculate Fleiss' Kappa for multiple raters.

    Args:
        ratings_matrix: n_items x n_categories matrix

    Returns: Fleiss' Kappa score

    Reference: Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters.
    """
    n_items, n_categories = ratings_matrix.shape
    n_raters = ratings_matrix.sum(axis=1)[0]

    # Proportion of all assignments to category j
    p_j = ratings_matrix.sum(axis=0) / (n_items * n_raters)

    # Calculate P_i for each item
    P_i = (np.sum(ratings_matrix ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))

    # Mean of P_i
    P_bar = np.mean(P_i)

    # Expected agreement
    P_e_bar = np.sum(p_j ** 2)

    # Fleiss' Kappa
    kappa = (P_bar - P_e_bar) / (1 - P_e_bar)

    return kappa


def analyze_response_variability(question_results: List[Dict]) -> pd.DataFrame:
    """
    Analyze response variability patterns across questions.

    Returns DataFrame with variability metrics
    """
    variability_data = []

    for q in question_results:
        # Extract all runs metrics
        runs = q.get('all_runs_metrics', [])
        if not runs:
            continue

        semantic_sims = [r['semantic_similarity'] for r in runs]
        bertscore_f1s = [r['bertscore_f1'] for r in runs]

        variability_data.append({
            'question_id': q['question_id'],
            'question_length': len(q['question_text'].split()),
            'answer_length': len(q['gold_answer'].split()),

            # Semantic similarity variability
            'sem_sim_mean': np.mean(semantic_sims),
            'sem_sim_std': np.std(semantic_sims),
            'sem_sim_cv': np.std(semantic_sims) / np.mean(semantic_sims) if np.mean(semantic_sims) > 0 else 0,
            'sem_sim_range': np.max(semantic_sims) - np.min(semantic_sims),

            # BERTScore variability
            'bert_f1_mean': np.mean(bertscore_f1s),
            'bert_f1_std': np.std(bertscore_f1s),
            'bert_f1_cv': np.std(bertscore_f1s) / np.mean(bertscore_f1s) if np.mean(bertscore_f1s) > 0 else 0,

            # Statistical tests
            'sem_sim_skewness': stats.skew(semantic_sims),
            'sem_sim_kurtosis': stats.kurtosis(semantic_sims),
        })

    return pd.DataFrame(variability_data)


def compare_question_difficulty(question_results: List[Dict]) -> pd.DataFrame:
    """
    Rank questions by difficulty based on model performance.

    Lower scores = harder questions
    """
    difficulty_data = []

    for q in question_results:
        # Composite difficulty score (lower = harder)
        difficulty_score = (
            q.get('mean_semantic_similarity', 0) * 0.4 +
            q.get('mean_bertscore_f1', 0) * 0.3 +
            q.get('mean_token_f1', 0) * 0.2 +
            q.get('mean_exact_match', 0) * 0.1
        )

        difficulty_data.append({
            'question_id': q['question_id'],
            'question_text': q['question_text'][:100],
            'difficulty_score': difficulty_score,
            'difficulty_rank': 0,  # Will be filled later
            'semantic_similarity': q.get('mean_semantic_similarity', 0),
            'bertscore_f1': q.get('mean_bertscore_f1', 0),
            'exact_match_rate': q.get('mean_exact_match', 0),
            'consistency': 1 - q.get('std_semantic_similarity', 0),  # High consistency = low std
        })

    df = pd.DataFrame(difficulty_data)
    df['difficulty_rank'] = df['difficulty_score'].rank().astype(int)
    df = df.sort_values('difficulty_rank')

    return df


def statistical_significance_test(group1_scores: List[float], 
                                   group2_scores: List[float]) -> Dict[str, Any]:
    """
    Perform statistical significance tests between two groups.

    Returns: Dict with test statistics
    """
    # Normality tests
    _, p_norm1 = stats.shapiro(group1_scores)
    _, p_norm2 = stats.shapiro(group2_scores)

    # Choose appropriate test
    if p_norm1 > 0.05 and p_norm2 > 0.05:
        # Both normal: use t-test
        t_stat, p_value = stats.ttest_ind(group1_scores, group2_scores)
        test_used = 't-test'
    else:
        # Non-normal: use Mann-Whitney U
        u_stat, p_value = stats.mannwhitneyu(group1_scores, group2_scores)
        test_used = 'Mann-Whitney U'
        t_stat = u_stat

    # Effect size (Cohen's d)
    mean1, mean2 = np.mean(group1_scores), np.mean(group2_scores)
    std1, std2 = np.std(group1_scores), np.std(group2_scores)
    pooled_std = np.sqrt((std1**2 + std2**2) / 2)
    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0

    return {
        'test_used': test_used,
        'statistic': t_stat,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'cohens_d': cohens_d,
        'effect_size_interpretation': interpret_cohens_d(cohens_d),
        'group1_mean': mean1,
        'group2_mean': mean2,
        'mean_difference': mean1 - mean2
    }


def interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return 'negligible'
    elif abs_d < 0.5:
        return 'small'
    elif abs_d < 0.8:
        return 'medium'
    else:
        return 'large'


def create_summary_statistics(question_results: List[Dict]) -> pd.DataFrame:
    """
    Create comprehensive summary statistics table.
    """
    summary_data = {
        'Metric': [],
        'Mean': [],
        'Std': [],
        'Min': [],
        'Q1': [],
        'Median': [],
        'Q3': [],
        'Max': []
    }

    metrics_to_summarize = [
        ('mean_semantic_similarity', 'Semantic Similarity'),
        ('mean_bertscore_f1', 'BERTScore F1'),
        ('mean_rouge1_f1', 'ROUGE-1 F1'),
        ('mean_token_f1', 'Token F1'),
        ('mean_exact_match', 'Exact Match Rate'),
        ('std_semantic_similarity', 'Consistency (Std Dev)')
    ]

    for metric_key, metric_name in metrics_to_summarize:
        values = [q.get(metric_key, 0) for q in question_results]

        summary_data['Metric'].append(metric_name)
        summary_data['Mean'].append(np.mean(values))
        summary_data['Std'].append(np.std(values))
        summary_data['Min'].append(np.min(values))
        summary_data['Q1'].append(np.percentile(values, 25))
        summary_data['Median'].append(np.median(values))
        summary_data['Q3'].append(np.percentile(values, 75))
        summary_data['Max'].append(np.max(values))

    return pd.DataFrame(summary_data)


# Visualization functions
def create_visualizations(question_results: List[Dict], output_dir: str = './results'):
    """
    Create comprehensive visualizations.

    Requires matplotlib, seaborn, plotly
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import plotly.graph_objects as go
        import plotly.express as px
    except ImportError:
        print("Visualization libraries not installed. Install with:")
        print("  pip install matplotlib seaborn plotly")
        return

    import os
    os.makedirs(output_dir, exist_ok=True)

    # 1. Distribution of semantic similarity scores
    semantic_sims = [q['mean_semantic_similarity'] for q in question_results]

    plt.figure(figsize=(10, 6))
    sns.histplot(semantic_sims, bins=20, kde=True)
    plt.xlabel('Mean Semantic Similarity')
    plt.ylabel('Frequency')
    plt.title('Distribution of Semantic Similarity Scores Across Questions')
    plt.savefig(f'{output_dir}/semantic_similarity_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Scatter plot: Performance vs Consistency
    plt.figure(figsize=(10, 6))
    x = [q['mean_semantic_similarity'] for q in question_results]
    y = [q['std_semantic_similarity'] for q in question_results]
    plt.scatter(x, y, alpha=0.6)
    plt.xlabel('Mean Semantic Similarity')
    plt.ylabel('Standard Deviation (Consistency)')
    plt.title('Performance vs Consistency')
    plt.savefig(f'{output_dir}/performance_vs_consistency.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Box plots for multiple metrics
    metrics_data = []
    for q in question_results:
        metrics_data.append({
            'Semantic\nSimilarity': q['mean_semantic_similarity'],
            'BERTScore\nF1': q['mean_bertscore_f1'],
            'ROUGE-1\nF1': q['mean_rouge1_f1'],
            'Token\nF1': q['mean_token_f1']
        })

    df_metrics = pd.DataFrame(metrics_data)

    plt.figure(figsize=(12, 6))
    df_metrics.boxplot()
    plt.ylabel('Score')
    plt.title('Distribution of Evaluation Metrics Across Questions')
    plt.xticks(rotation=0)
    plt.savefig(f'{output_dir}/metrics_boxplot.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Interactive heatmap of question performance
    heatmap_data = []
    for q in question_results:
        heatmap_data.append([
            q['mean_semantic_similarity'],
            q['mean_bertscore_f1'],
            q['mean_rouge1_f1'],
            q['mean_token_f1'],
            q['mean_exact_match']
        ])

    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        x=['Semantic Sim', 'BERTScore F1', 'ROUGE-1 F1', 'Token F1', 'Exact Match'],
        y=[q['question_id'] for q in question_results],
        colorscale='RdYlGn'
    ))
    fig.update_layout(
        title='Question Performance Heatmap',
        xaxis_title='Metric',
        yaxis_title='Question ID',
        height=max(400, len(question_results) * 20)
    )
    fig.write_html(f'{output_dir}/performance_heatmap.html')

    print(f"✓ Visualizations saved to {output_dir}/")


if __name__ == "__main__":
    print("Advanced Analysis Module")
    print("Import this module to use advanced analysis functions")
