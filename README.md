# Short Answer Question Analysis Framework

A robust, research-based framework for analyzing short answer questions from language models with multiple evaluation metrics.

## Overview

This framework implements state-of-the-art evaluation metrics from Natural Language Processing research for automated short answer grading (ASAG). It provides comprehensive analysis across multiple runs of questions, aggregating results at both question and model levels.

## Research Foundation

This framework is based on peer-reviewed research in NLP evaluation:

### Key Metrics Implemented

1. **Semantic Similarity (Sentence-BERT)**
   - Reference: Reimers & Gurevych (2019) - "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"
   - Measures semantic meaning using contextual embeddings
   - Range: [0, 1], higher is better

2. **BERTScore**
   - Reference: Zhang et al. (2020) - "BERTScore: Evaluating Text Generation with BERT"
   - Contextual embeddings-based metric with precision, recall, and F1
   - Accounts for paraphrasing and semantic equivalence

3. **ROUGE Scores**
   - Reference: Lin (2004) - "ROUGE: A Package for Automatic Evaluation of Summaries"
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap
   - ROUGE-L: Longest common subsequence
   - Used extensively in summarization and text generation evaluation

4. **BLEU Score**
   - Reference: Papineni et al. (2002) - "BLEU: a Method for Automatic Evaluation of Machine Translation"
   - Modified n-gram precision with brevity penalty
   - Originally for machine translation, adapted for short answers

5. **Token-level F1**
   - Used in SQuAD and similar QA benchmarks
   - Precision, recall, and F1 at word-token level
   - Simple but effective for exact word matching

6. **Exact Match**
   - Binary metric (0 or 1)
   - Strictest evaluation criterion

### Statistical Analysis

- **Inter-rater Reliability**: Cohen's Kappa, Fleiss' Kappa
- **Consistency Metrics**: Standard deviation, coefficient of variation
- **Correlation**: Pearson and Spearman correlation
- **Statistical Tests**: t-tests, Mann-Whitney U, effect sizes (Cohen's d)

## Installation

```bash
# Clone or download the framework
git clone <repository-url>
cd short-answer-framework

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (automatic on first run)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## Quick Start

### 1. Basic Usage

```python
from short_answer_analyzer import main

# Analyze your JSONL file
question_results, model_results = main(
    input_file='your_responses.jsonl',
    output_dir='./results'
)

print(f"Analyzed {len(question_results)} questions")
print(f"Average Semantic Similarity: {model_results['model_overall_metrics']['mean_semantic_similarity_avg']:.4f}")
```

### 2. Input Data Format

Your JSONL file should have one JSON object per line with this structure:

```json
{
  "timestamp": "2025-12-19 00:52:12",
  "model": "anthropic/claude-sonnet-4.5",
  "category": "SHORT_ANSWER",
  "question_id": "q_003_North",
  "run_number": 1,
  "question_text": "In North India, what types of stove or cooking setup is used for making traditional dishes?",
  "gold_answer": "A chulha (a wood fire stove made of clay) or a gas stove is used to make traditional dishes.",
  "parsed_answer": "In North India, traditional dishes are commonly prepared using a chulha (clay or brick stove fired by wood or cow dung), tandoor (cylindrical clay oven), or increasingly, LPG gas stoves."
}
```

**Required fields:**
- `question_id`: Unique identifier for the question
- `question_text`: The question being asked
- `gold_answer`: Reference/correct answer
- `parsed_answer`: Model's generated answer
- `run_number`: Run iteration (1-30)
- `model`: Model identifier

### 3. Output Files

The framework generates 4 output files:

1. **`question_level_analysis.csv`** - Aggregated metrics for each question
   - Mean scores across all runs
   - Standard deviations (consistency measures)
   - Min/max values
   - Coefficient of variation

2. **`individual_runs_details.csv`** - Detailed metrics for every single run
   - All evaluation metrics for each response
   - Useful for deep-dive analysis

3. **`model_overall_summary.json`** - Model-level aggregate statistics
   - Overall performance metrics
   - Cross-question averages
   - Consistency measures

4. **`analysis_report.txt`** - Human-readable summary report
   - Top performing questions
   - Worst performing questions
   - Key insights

## Advanced Usage

### Compare Multiple Models

```python
from short_answer_analyzer import main
import pandas as pd

models = {
    'Model A': 'modelA_responses.jsonl',
    'Model B': 'modelB_responses.jsonl',
    'Model C': 'modelC_responses.jsonl'
}

comparison = {}
for model_name, file_path in models.items():
    _, results = main(file_path, f'./results/{model_name}')
    comparison[model_name] = {
        'Semantic Similarity': results['model_overall_metrics']['mean_semantic_similarity_avg'],
        'BERTScore F1': results['model_overall_metrics']['mean_bertscore_f1_avg'],
        'ROUGE-1 F1': results['model_overall_metrics']['mean_rouge1_f1_avg'],
        'Exact Match': results['model_overall_metrics']['mean_exact_match_avg']
    }

df = pd.DataFrame(comparison).T
print(df)
df.to_csv('./results/model_comparison.csv')
```

### Analyze Specific Questions

```python
from short_answer_analyzer import ShortAnswerEvaluator, QuestionAnalyzer
import json

# Load data
with open('responses.jsonl', 'r') as f:
    all_data = [json.loads(line) for line in f]

# Filter for specific question
question_runs = [d for d in all_data if d['question_id'] == 'q_003_North']

# Analyze
evaluator = ShortAnswerEvaluator()
analyzer = QuestionAnalyzer(evaluator)
result = analyzer.analyze_question_runs(question_runs)

print(f"Mean Semantic Similarity: {result['mean_semantic_similarity']:.4f}")
print(f"Consistency (Std Dev): {result['std_semantic_similarity']:.4f}")
```

### Advanced Statistical Analysis

```python
from advanced_analysis import (
    analyze_response_variability,
    compare_question_difficulty,
    statistical_significance_test,
    create_summary_statistics,
    create_visualizations
)

# Variability analysis
variability_df = analyze_response_variability(question_results)
print(variability_df.head())

# Question difficulty ranking
difficulty_df = compare_question_difficulty(question_results)
print("\nHardest questions:")
print(difficulty_df.head(5))

# Statistical comparison
model1_scores = [q['mean_semantic_similarity'] for q in model1_results]
model2_scores = [q['mean_semantic_similarity'] for q in model2_results]
sig_test = statistical_significance_test(model1_scores, model2_scores)
print(f"\nStatistical test: {sig_test['test_used']}")
print(f"P-value: {sig_test['p_value']:.4f}")
print(f"Effect size: {sig_test['cohens_d']:.3f} ({sig_test['effect_size_interpretation']})")

# Generate visualizations
create_visualizations(question_results, './results/plots')
```

## Metric Interpretation Guide

### Semantic Similarity (Primary Metric)
- **0.9 - 1.0**: Excellent - Semantically nearly identical
- **0.8 - 0.9**: Very Good - High semantic overlap, minor differences
- **0.7 - 0.8**: Good - Captures main meaning, some variation
- **0.6 - 0.7**: Fair - Partial semantic match
- **< 0.6**: Poor - Significant semantic divergence

### BERTScore F1
- **> 0.9**: Excellent contextual match
- **0.8 - 0.9**: Good match with contextual understanding
- **0.7 - 0.8**: Fair match
- **< 0.7**: Weak match

### ROUGE Scores
- **ROUGE-1**: Word-level overlap (higher = more shared words)
- **ROUGE-2**: Phrase-level overlap (bigrams)
- **ROUGE-L**: Sentence structure similarity

### Consistency (Standard Deviation)
- **< 0.05**: Very consistent (excellent)
- **0.05 - 0.10**: Consistent (good)
- **0.10 - 0.15**: Moderate variation
- **> 0.15**: High variation (investigate further)

### Coefficient of Variation (CV)
- **< 10%**: Low variability
- **10% - 20%**: Moderate variability
- **> 20%**: High variability

## Research Best Practices

### When to Use Each Metric

1. **Primary Decision Metric**: Semantic Similarity (Sentence-BERT)
   - Best for overall semantic understanding
   - Robust to paraphrasing

2. **Secondary Validation**: BERTScore F1
   - Contextual embeddings provide nuanced understanding
   - Good for detecting semantic equivalence

3. **Lexical Precision**: ROUGE-L or Token F1
   - When exact wording matters
   - Terminology-specific domains

4. **Strictest Evaluation**: Exact Match
   - When only exact answers are acceptable
   - Factual QA with clear answers

### Statistical Significance

When comparing models, always report:
1. Mean scores with standard deviations
2. Statistical test results (p-values)
3. Effect sizes (Cohen's d)
4. Sample sizes

### Inter-rater Reliability

For human-model agreement studies:
- **Cohen's Kappa** (2 raters): > 0.6 is substantial
- **Fleiss' Kappa** (3+ raters): > 0.4 is moderate, > 0.6 is substantial

## Troubleshooting

### Common Issues

1. **Out of Memory Error**
   ```python
   # Use smaller batch sizes or lighter models
   evaluator = ShortAnswerEvaluator(model_name='all-MiniLM-L6-v2')  # Smaller
   # Instead of 'all-mpnet-base-v2'  # Larger
   ```

2. **Slow Processing**
   - BERTScore is computationally intensive
   - Process in batches or use GPU if available
   ```python
   import torch
   device = 'cuda' if torch.cuda.is_available() else 'cpu'
   ```

3. **Missing NLTK Data**
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('punkt_tab')
   ```

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{short_answer_framework,
  title={Short Answer Question Analysis Framework},
  author={Your Name},
  year={2025},
  note={Research-based ASAG evaluation framework}
}
```

### Key Research References

```bibtex
@inproceedings{reimers2019sentence,
  title={Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks},
  author={Reimers, Nils and Gurevych, Iryna},
  booktitle={EMNLP},
  year={2019}
}

@inproceedings{zhang2020bertscore,
  title={BERTScore: Evaluating Text Generation with BERT},
  author={Zhang, Tianyi and Kishore, Varsha and Wu, Felix and Weinberger, Kilian Q and Artzi, Yoav},
  booktitle={ICLR},
  year={2020}
}

@inproceedings{lin2004rouge,
  title={ROUGE: A Package for Automatic Evaluation of Summaries},
  author={Lin, Chin-Yew},
  booktitle={ACL Workshop},
  year={2004}
}
```

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## License

MIT License - See LICENSE file for details

## Support

For issues or questions:
- Open an issue on GitHub
- Email: your.email@example.com

## Changelog

### Version 1.0.0 (2025-12-19)
- Initial release
- Core evaluation metrics implemented
- Question and model-level analysis
- Advanced statistical analysis module
- Visualization capabilities

---

**Framework developed based on peer-reviewed NLP research for robust and reliable short answer evaluation.**
