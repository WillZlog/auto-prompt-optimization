# A Cross-Model Evaluation of Automated Prompt Engineering

This repository contains the experimental framework, evaluation results, and statistical analysis accompanying the research paper *Can Artificial Intelligence Generate Better Prompts Than Humans? A Cross-Model Evaluation of Automated Prompt Engineering* by William Albin Zieme.

## Overview

This study investigates the effectiveness, generalization, and computational cost of automated prompt engineering across two large language models and three benchmark families.

Five prompting strategies are evaluated:

- **Original:** Unmodified benchmark prompts.
- **Human:** Manually engineered prompts.
- **Single-Generation:** A single AI-generated prompt without iterative optimization.
- **APE:** Automatic Prompt Engineer, using candidate generation and selection.
- **OPRO:** Optimization by PROmpting, using iterative performance feedback.

The experimental framework evaluates GPT-5.4 and Claude Haiku 4.5, using GPT-5.4 mini as the prompt-generation and optimization model.

## Results

The following results represent aggregate held-out accuracy across 19 shared benchmark tasks and both target models.

| Method | Test Accuracy | Optimization Cost (USD) |
|---|---:|---:|
| Original | 58.65% | — |
| Human | 71.65% | — |
| Single-Generation | 73.05% | $0.21 |
| APE | 73.87% | $19.11 |
| OPRO | 72.52% | $20.83 |

Single-Generation captured most of the observed accuracy improvement achieved by APE while requiring substantially fewer computational resources.

Optimization costs exclude held-out evaluation costs and human labor.

## Repository Structure

    auto-prompt-optimization/
    ├── analysis/
    │   ├── analyze_results.py
    │   └── statistical_analysis.py
    ├── config/
    │   ├── analysis_config.json
    │   └── study_config.yaml
    ├── prompts/
    │   └── human_prompts.yaml
    ├── results/
    │   └── exports/
    ├── src/
    │   └── main.py
    ├── tests/
    ├── requirements.txt
    └── LICENSE

## Installation

Clone the repository:

    git clone https://github.com/WillZlog/auto-prompt-optimization.git
    cd auto-prompt-optimization

Install the required dependencies:

    pip install -r requirements.txt

## Reproducing the Results

The published aggregate results and statistical comparisons can be independently recalculated from the included evaluation artifacts without API credentials or additional model calls.

### Accuracy and Cost Analysis

    python analysis/analyze_results.py

### Statistical Analysis

Primary model-task analysis:

    python analysis/statistical_analysis.py --mode model-task

Task-averaged sensitivity analysis:

    python analysis/statistical_analysis.py --mode task-average

The statistical analysis implements exact two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction across all ten pairwise comparisons.

### Regression Tests

    python -m unittest discover -s tests

## Benchmarks

The study evaluates tasks from three established benchmark families:

- [LMentry](https://github.com/aviaefrat/lmentry)
- [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard)
- [BIG-Bench Extra Hard](https://github.com/google-deepmind/bbeh)

The primary cross-model analysis includes 19 shared tasks, with 15 development examples and 70 held-out test examples per task.

## Data Availability and Reproducibility

This repository includes task-level evaluation results, aggregate results, sanitized API usage records, human-written prompts, experimental configurations, and statistical analysis outputs.

Raw benchmark examples, model requests and responses, and experimental databases are not distributed in this release due to redistribution and privacy considerations.

The included artifacts support independent reproduction of the reported aggregate and statistical analyses. Exact replication of the original experiment is limited by the availability of historical benchmark snapshots, source revisions, and prompt provenance records.

API costs are estimated using official provider list prices verified on December 3, 2026.

## Citation

Citation information will be updated upon publication of the accompanying research paper.

## License

The original software in this repository is distributed under the MIT License. See LICENSE for details. Third-party benchmarks remain subject to their respective licensing terms.
