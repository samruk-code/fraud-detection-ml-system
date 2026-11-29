# Fraud Detection ML System

An end-to-end machine learning system for detecting fraudulent transactions: data ingestion, feature engineering, model training, evaluation, and real-time scoring.

> **Status:** Initial scaffold. Sections marked _(planned)_ describe the intended design and are not yet implemented.

## Overview

Fraud detection is a highly imbalanced classification problem (typically <1% positive class) where false negatives cost money and false positives hurt customer experience. This project aims to provide:

- A reproducible training pipeline with time-aware validation
- Handling of class imbalance (class weights, resampling, threshold tuning)
- Metrics suited to imbalanced data (PR-AUC, recall at fixed precision, cost-based metrics)
- A low-latency inference API for real-time scoring
- Monitoring for data drift and model performance decay _(planned)_

## Project Structure _(planned)_

```
fraud-detection-ml-system/
├── data/
│   ├── raw/             # Original, immutable data
│   └── processed/       # Cleaned and feature-engineered data
├── notebooks/           # Exploratory analysis
├── src/
│   ├── data/            # Loading, validation, splitting
│   ├── features/        # Feature engineering
│   ├── models/          # Training, evaluation, inference
│   ├── api/             # Serving layer (e.g. FastAPI)
│   └── monitoring/      # Drift and performance monitoring
├── tests/
├── configs/             # Model and pipeline configuration
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip or conda

### Installation

```bash
git clone <repo-url>
cd fraud-detection-ml-system
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data

Place your dataset in `data/raw/`. A common public option for prototyping is the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Data files are not committed to version control.

## Usage _(planned)_

```bash
# Train a model
python -m src.models.train --config configs/default.yaml

# Evaluate
python -m src.models.evaluate --model models/latest

# Serve predictions
uvicorn src.api.main:app --reload
```

Example scoring request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount": 120.50, "merchant_category": "electronics", "hour": 3}'
```

## Modeling Approach

| Stage | Approach |
|-------|----------|
| Baseline | Logistic regression |
| Main models | Gradient boosting (XGBoost / LightGBM) |
| Imbalance | Class weights, SMOTE / undersampling, threshold tuning |
| Validation | Time-based split to avoid leakage |
| Metrics | PR-AUC, recall @ fixed precision, expected cost |
| Explainability | SHAP values for per-transaction reasons |

## Roadmap

- [ ] Project scaffolding and environment setup
- [ ] Data ingestion and validation
- [ ] Exploratory data analysis
- [ ] Baseline model and evaluation
- [ ] Feature engineering (velocity, aggregates, geo/time features)
- [ ] Gradient boosting models and hyperparameter tuning
- [ ] Inference API
- [ ] Containerization (Docker)
- [ ] Monitoring and drift detection
- [ ] CI with tests and linting

## Testing

```bash
pytest tests/
```

## Contributing

1. Create a feature branch
2. Make changes with tests
3. Open a pull request

## License

TBD
