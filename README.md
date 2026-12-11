# Fraud Analyst Copilot
[![CI](https://github.com/Janani08/fraud-analyst-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Janani08/fraud-analyst-copilot/actions/workflows/ci.yml)

An explainable, agentic AI decision-support system for financial fraud investigation.

## Business Problem

Fraud analysts must investigate large volumes of suspicious transactions under limited time and review capacity. Traditional fraud detection models provide risk scores but offer limited support for evidence gathering, interpretation and investigation documentation.

## Solution

An end-to-end AI application combining predictive machine learning, explainability, retrieval-augmented generation and agentic investigation workflows.
The application prioritizes suspicious transactions, gathers historical evidence, explains model predictions and generates investigation reports to support evidence-based human decisions.

## Key Features

- Financial transaction ingestion, validation and storage using Parquet and DuckDB.
- Fraud risk prediction using XGBoost, compared against a logistic regression baseline.
- Risk-ranked investigation queue with configurable review capacity.
- Transaction-level model explanations using SHAP.
- Analysis of historical sender and recipient activity.
- AI-assisted investigation using LangGraph and analytical tools.
- Retrieval of relevant EU regulations and EBA guidance using RAG.
- Structured investigation reports with evidence citations and output validation.
- Human review with documented decisions and rationale.
- Exportable audit records containing evidence, reports, tool executions and analyst decisions.

## System Architecture

```mermaid
flowchart TD
    A[PaySim Dataset] --> B[Data Validation]
    B --> C[Parquet Storage]
    B --> D[Feature Engineering]
    D --> E[Model Training and Evaluation]
    C --> F[DuckDB]
    E --> G[Fraud Alert Queue]
    G --> H[Streamlit Application]
    H --> I[Investigation Agent]
    F --> I
    E --> I
    I --> J[SHAP Explanations]
    I --> K[Historical Evidence]
    I --> L[Regulatory Guidance]
    J --> M[Investigation Report]
    K --> M
    L --> M
    M --> N[Output Validation]
    N --> O[Human Review]
    O --> P[Audit Record]
```

## Dataset

The project uses the [PaySim synthetic financial transaction dataset](https://www.kaggle.com/datasets/ealaxi/paysim1).
| Metric | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Fraud-labelled transactions | 8,213 |
| Fraud prevalence | 0.1291% |
| Original CSV size | 470.67 MiB |
| Parquet file size | 183.51 MiB |
| Storage reduction | 61.01% |
| Held-out transactions scored | 123,580 |
| Prioritized alerts | 1,232 |
| Review rate | 0.9969% |

All transactions remain accessible for investigation by transaction ID. The alert queue prioritizes transactions from the held-out test partition using an assumed review capacity of 1%.
### Review Capacity

Review capacity represents the proportion of transactions that fraud analysts can investigate given limited time and operational resources.

This project assumes a review capacity of 1%, prioritizing transactions with the highest model risk scores. The decision threshold is selected to maximize fraud detection within this constraint.

Of the 123,580 held-out transactions, 1,232 are flagged for investigation, resulting in a review rate of 0.9969%.

The 1% capacity is a configurable experimental assumption rather than an industry-defined threshold.

## Regulatory Knowledge Base

The RAG knowledge base draws on European financial fraud regulations and guidance, including:

- Commission Delegated Regulation (EU) 2018/389 — transaction monitoring, fraud risk factors and strong customer authentication.
- European Banking Authority (EBA) Single Rulebook Q&A — payment fraud classification.
- EBA and ECB 2025 Report on Payment Fraud — emerging fraud patterns and authentication risks.

Each knowledge base entry includes its source, regulatory reference, summary and original publication link. Retrieved guidance is cited in the investigation report.

[View knowledge base](docs/knowledge_base.json)

## Technology Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langgraph&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-475569?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-F55036?style=flat-square)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=flat-square&logo=duckdb&logoColor=black)
![Parquet](https://img.shields.io/badge/Parquet-475569?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=flat-square&logo=uv&logoColor=white)

## Local Development

Install dependencies:

```bash
uv sync
```

Run tests and code quality checks:

```bash
uv run pytest -q
uv run ruff check .
```

After downloading the dataset and training the model, prepare the application files:

```bash
uv run python -m fraud_analyst_copilot.prepare_storage
uv run python -m fraud_analyst_copilot.queue
```

Configure `GROQ_API_KEY` as an environment variable and launch the application:

```bash
uv run streamlit run app.py
```

## Technical Documentation

- [Data and feature engineering](docs/data.md)
- [Model development and evaluation](docs/model.md)
- [Regulatory knowledge base](docs/knowledge_base.json)


## Scope and Limitations

- Model evaluation is based on synthetic financial transaction data.
- Model risk scores are not calibrated fraud probabilities.
- Investigation evidence is limited to the information available in the dataset.
- Analyst reviews are session-based and can be exported as JSON records.

## Development Status

The investigation pipeline and local Streamlit application are implemented. Current work focuses on interface improvements, public deployment, model optimization and LLM evaluation.



Under active development. Implementation progress, evaluation results and technical decisions will be documented incrementally.
