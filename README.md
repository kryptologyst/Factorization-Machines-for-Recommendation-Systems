# Factorization Machines for Recommendation Systems

A production-ready implementation of Factorization Machines for recommendation systems with comprehensive evaluation, interactive demos, and proper software engineering practices.

## Overview

This project implements Factorization Machines (FM) - a powerful technique for capturing pairwise feature interactions in high-dimensional sparse datasets. FM models are particularly effective for recommendation systems where we need to model complex interactions between users, items, and contextual features.

## Features

- **Modern Factorization Machine Implementation**: Proper FM with feature interactions and regularization
- **Comprehensive Baselines**: Popularity, User-kNN, Item-kNN for comparison
- **Rich Evaluation Metrics**: Precision@K, Recall@K, MAP@K, NDCG@K, HitRate, Coverage, Novelty, Diversity
- **Interactive Demo**: Streamlit/Gradio interface for exploring recommendations
- **Production-Ready**: Type hints, comprehensive testing, CI/CD, proper documentation
- **Extensible Architecture**: Easy to add new models and evaluation metrics

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Factorization-Machines-for-Recommendation-Systems.git
cd Factorization-Machines-for-Recommendation-Systems

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from src.models.factorization_machine import FactorizationMachine
from src.data.dataset import RecommendationDataset
from src.evaluation.metrics import evaluate_model

# Load data
dataset = RecommendationDataset.load_from_csv('data/processed/interactions.csv')

# Initialize and train model
fm = FactorizationMachine(
    n_features=dataset.n_features,
    latent_dim=64,
    learning_rate=0.01,
    reg_param=0.01
)

# Train
fm.fit(dataset.train_data, epochs=100)

# Evaluate
metrics = evaluate_model(fm, dataset.test_data)
print(f"NDCG@10: {metrics['ndcg@10']:.4f}")
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run scripts/demo.py

# Or launch Gradio demo
python scripts/gradio_demo.py
```

## Dataset Format

The project expects data in the following canonical format:

### interactions.csv
```csv
user_id,item_id,timestamp,rating
1,101,2023-01-01,5
1,102,2023-01-02,4
2,101,2023-01-03,3
...
```

### items.csv
```csv
item_id,title,category,features
101,Movie A,Action,"action,thriller"
102,Movie B,Comedy,"comedy,romance"
...
```

### users.csv (optional)
```csv
user_id,age,gender,location
1,25,M,NYC
2,30,F,LA
...
```

## Project Structure

```
├── src/                    # Source code
│   ├── models/            # Model implementations
│   ├── data/              # Data loading and preprocessing
│   ├── evaluation/        # Evaluation metrics and utilities
│   └── utils/              # Utility functions
├── configs/               # Configuration files
├── data/                  # Data storage
│   ├── raw/              # Raw datasets
│   └── processed/        # Processed datasets
├── notebooks/             # Jupyter notebooks for exploration
├── scripts/               # Training and demo scripts
├── tests/                 # Unit tests
├── assets/                # Plots, images, and other assets
└── docs/                  # Documentation
```

## Models Implemented

### Factorization Machine
- **Architecture**: Proper FM with pairwise feature interactions
- **Features**: User-item interactions, categorical features, numerical features
- **Optimization**: SGD with momentum, regularization
- **Hyperparameters**: Latent dimension, learning rate, regularization strength

### Baseline Models
- **Popularity**: Most popular items globally
- **User-kNN**: Collaborative filtering based on user similarity
- **Item-kNN**: Collaborative filtering based on item similarity

## Evaluation Metrics

### Ranking Metrics
- **Precision@K**: Fraction of relevant items in top-K recommendations
- **Recall@K**: Fraction of relevant items found in top-K recommendations
- **MAP@K**: Mean Average Precision at K
- **NDCG@K**: Normalized Discounted Cumulative Gain at K
- **HitRate@K**: Fraction of users with at least one relevant item in top-K

### Diversity Metrics
- **Coverage**: Fraction of items that can be recommended
- **Novelty**: Average popularity of recommended items
- **Diversity**: Intra-list diversity using cosine similarity
- **Popularity Bias**: Distribution of recommendation popularity

## Configuration

Models and experiments are configured via YAML files in the `configs/` directory:

```yaml
# configs/fm_config.yaml
model:
  name: "factorization_machine"
  latent_dim: 64
  learning_rate: 0.01
  reg_param: 0.01
  epochs: 100

data:
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
  min_interactions: 5

evaluation:
  metrics: ["precision@10", "recall@10", "ndcg@10", "map@10"]
  k_values: [5, 10, 20]
```

## Training and Evaluation

### Command Line Interface

```bash
# Train a model
python scripts/train.py --config configs/fm_config.yaml

# Evaluate models
python scripts/evaluate.py --model_path models/fm_model.pkl

# Run experiments
python scripts/run_experiments.py --config configs/experiment_config.yaml
```

### Programmatic API

```python
from src.experiments.experiment_runner import ExperimentRunner

# Run comprehensive experiments
runner = ExperimentRunner(config_path='configs/experiment_config.yaml')
results = runner.run_all_experiments()

# Generate leaderboard
leaderboard = runner.generate_leaderboard(results)
```

## Advanced Features

### Feature Engineering
- **Categorical Features**: One-hot encoding with feature hashing
- **Numerical Features**: Min-max normalization
- **Temporal Features**: Time-based features and seasonality
- **Content Features**: Text embeddings using sentence-transformers

### Model Ablations
- With/without content features
- Different latent dimensions
- Various regularization strengths
- Feature interaction orders

### Hyperparameter Optimization
- Grid search over key hyperparameters
- Bayesian optimization for efficient search
- Cross-validation for robust evaluation

## API Service (Optional)

Deploy a FastAPI service for real-time recommendations:

```bash
# Start API server
python scripts/api_server.py --port 8000

# Test API
curl -X POST "http://localhost:8000/recommend" \
     -H "Content-Type: application/json" \
     -d '{"user_id": 1, "top_k": 10}'
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black src/ tests/
ruff check src/ tests/

# Type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{factorization_machines_recommendation,
  title={Factorization Machines for Recommendation Systems},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Factorization-Machines-for-Recommendation-Systems}
}
```

## Acknowledgments

- Original Factorization Machine paper by Steffen Rendle
- Scikit-learn for machine learning utilities
- Implicit library for collaborative filtering baselines
- Streamlit and Gradio for interactive demos
# Factorization-Machines-for-Recommendation-Systems
