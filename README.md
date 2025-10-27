# GalaxyRAG: Graph Retrieval-Augmented Generation for Enterprise Knowledge Systems

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Overview

**GalaxyRAG** is a hybrid GraphRAG framework that integrates knowledge graphs and index graphs for enterprise-level question answering. Built on the distributed graph database Galaxybase, it enables scalable multi-hop reasoning through an iterative step-wise reasoning loop without requiring fine-tuning.

## Datasets

We evaluate GalaxyRAG on three widely-used multi-hop reasoning benchmarks and one enterprise scenario:

**Public Benchmarks:**
- **HotpotQA**: Multi-document reasoning question-answer pairs
- **2WikiMultiHopQA**: Diverse question types requiring multi-hop reasoning
- **MuSiQue**: Complex multi-hop reasoning scenarios

**Enterprise Scenario:**
- **Galaxybase Doc**: Real-world technical documentation from Galaxybase graph database, featuring complex reasoning over lengthy technical descriptions and cross-referencing configuration details typical of enterprise deployment scenarios

All datasets are provided in the `datasets/` directory with the following structure:
- `corpus.json` or `corpus.pdf`: Document collection
- `qa.json`: Question-answer pairs with supporting facts

## Evaluation

We propose a **two-stage hybrid evaluation protocol** that combines deterministic matching and semantic assessment:

1. **Stage 1 (Deterministic)**: Exact string matching for objectivity and reproducibility
2. **Stage 2 (Semantic)**: LLM-based evaluation with discrete semantic options for unmatched samples

Evaluation scripts are provided in `evalution/`:
- `eval_Hybrid Evaluation.py`: Two-stage hybrid evaluation protocol
- `eval_LLM-as-a-Judge.py`: LLM-as-a-judge multi-dimensional evaluation



