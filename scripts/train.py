#!/usr/bin/env python3
"""Training script for Factorization Machine and baseline models."""

import argparse
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import RecommendationDataset
from src.models.factorization_machine import FactorizationMachine
from src.models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import evaluate_model
from src.utils import load_config, save_config, set_seed, ensure_dir

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def split_data(
    interactions: List[Tuple[int, int, float]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
    """Split interactions into train/val/test sets.
    
    Args:
        interactions: List of interactions.
        train_ratio: Training set ratio.
        val_ratio: Validation set ratio.
        test_ratio: Test set ratio.
        seed: Random seed.
        
    Returns:
        Tuple of (train, val, test) interaction lists.
    """
    set_seed(seed)
    
    # Convert to DataFrame for easier handling
    df = pd.DataFrame(interactions, columns=['user_id', 'item_id', 'rating'])
    
    # Split by users to ensure each user appears in only one set
    unique_users = df['user_id'].unique()
    train_users, temp_users = train_test_split(unique_users, test_size=1-train_ratio, random_state=seed)
    val_users, test_users = train_test_split(temp_users, test_size=test_ratio/(val_ratio+test_ratio), random_state=seed)
    
    # Create splits
    train_interactions = df[df['user_id'].isin(train_users)].values.tolist()
    val_interactions = df[df['user_id'].isin(val_users)].values.tolist()
    test_interactions = df[df['user_id'].isin(test_users)].values.tolist()
    
    # Convert back to tuples
    train_interactions = [(int(u), int(i), float(r)) for u, i, r in train_interactions]
    val_interactions = [(int(u), int(i), float(r)) for u, i, r in val_interactions]
    test_interactions = [(int(u), int(i), float(r)) for u, i, r in test_interactions]
    
    logger.info(f"Data split: {len(train_interactions)} train, {len(val_interactions)} val, {len(test_interactions)} test")
    
    return train_interactions, val_interactions, test_interactions


def train_factorization_machine(
    train_interactions: List[Tuple[int, int, float]],
    val_interactions: List[Tuple[int, int, float]],
    config: Dict
) -> FactorizationMachine:
    """Train Factorization Machine model.
    
    Args:
        train_interactions: Training interactions.
        val_interactions: Validation interactions.
        config: Model configuration.
        
    Returns:
        Trained FactorizationMachine model.
    """
    logger.info("Training Factorization Machine...")
    
    # Get dimensions
    n_users = max(u for u, _, _ in train_interactions) + 1
    n_items = max(i for _, i, _ in train_interactions) + 1
    n_features = n_users + n_items  # Simple feature encoding
    
    # Initialize model
    model = FactorizationMachine(
        n_features=n_features,
        latent_dim=config['model']['latent_dim'],
        learning_rate=config['model']['learning_rate'],
        reg_param=config['model']['reg_param'],
        epochs=config['model']['epochs'],
        batch_size=config['model']['batch_size'],
        early_stopping_patience=config['model']['early_stopping']['patience'],
        random_state=config['experiment']['seed']
    )
    
    # Prepare training data
    X_train = [(user_id, item_id) for user_id, item_id, _ in train_interactions]
    y_train = [rating for _, _, rating in train_interactions]
    
    X_val = [(user_id, item_id) for user_id, item_id, _ in val_interactions]
    y_val = [rating for _, _, rating in val_interactions]
    
    # Train model
    model.fit(X_train, y_train, X_val, y_val)
    
    logger.info("Factorization Machine training completed")
    return model


def train_baseline_models(
    train_interactions: List[Tuple[int, int, float]],
    config: Dict
) -> Dict[str, object]:
    """Train baseline models.
    
    Args:
        train_interactions: Training interactions.
        config: Configuration.
        
    Returns:
        Dictionary of trained models.
    """
    logger.info("Training baseline models...")
    
    models = {}
    
    # Popularity model
    models['popularity'] = PopularityRecommender().fit(train_interactions)
    
    # User-kNN model
    models['user_knn'] = UserKNNRecommender(
        k=config.get('models', {}).get('user_knn', {}).get('k', 20),
        similarity=config.get('models', {}).get('user_knn', {}).get('similarity', 'cosine')
    ).fit(train_interactions)
    
    # Item-kNN model
    models['item_knn'] = ItemKNNRecommender(
        k=config.get('models', {}).get('item_knn', {}).get('k', 20),
        similarity=config.get('models', {}).get('item_knn', {}).get('similarity', 'cosine')
    ).fit(train_interactions)
    
    logger.info("Baseline models training completed")
    return models


def evaluate_models(
    models: Dict[str, object],
    test_interactions: List[Tuple[int, int, float]],
    train_interactions: List[Tuple[int, int, float]],
    items: Dict = None,
    k_values: List[int] = [5, 10, 20]
) -> Dict[str, Dict[str, float]]:
    """Evaluate all models.
    
    Args:
        models: Dictionary of trained models.
        test_interactions: Test interactions.
        train_interactions: Training interactions.
        items: Item metadata.
        k_values: K values for ranking metrics.
        
    Returns:
        Dictionary of evaluation results.
    """
    logger.info("Evaluating models...")
    
    results = {}
    
    for model_name, model in models.items():
        logger.info(f"Evaluating {model_name}...")
        
        try:
            metrics = evaluate_model(
                model=model,
                test_interactions=test_interactions,
                train_interactions=train_interactions,
                items=items,
                k_values=k_values
            )
            results[model_name] = metrics
            
            # Log key metrics
            logger.info(f"{model_name} - NDCG@10: {metrics.get('ndcg@10', 0):.4f}, "
                       f"Precision@10: {metrics.get('precision@10', 0):.4f}")
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            results[model_name] = {}
    
    return results


def save_results(
    results: Dict[str, Dict[str, float]],
    models: Dict[str, object],
    output_dir: Path,
    config: Dict
) -> None:
    """Save evaluation results and models.
    
    Args:
        results: Evaluation results.
        models: Trained models.
        output_dir: Output directory.
        config: Configuration.
    """
    ensure_dir(output_dir)
    
    # Save results as CSV
    results_df = pd.DataFrame(results).T
    results_df.to_csv(output_dir / 'evaluation_results.csv')
    
    # Save configuration
    save_config(config, output_dir / 'config.yaml')
    
    # Save models
    for model_name, model in models.items():
        model_path = output_dir / f'{model_name}_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
    
    logger.info(f"Results saved to {output_dir}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train recommendation models')
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Configuration file')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='models', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config['experiment']['seed'] = args.seed
    
    # Set random seed
    set_seed(args.seed)
    
    # Load data
    data_dir = Path(args.data_dir)
    dataset = RecommendationDataset.load_from_csv(
        interactions_path=data_dir / 'interactions.csv',
        items_path=data_dir / 'items.csv',
        users_path=data_dir / 'users.csv'
    )
    
    logger.info(f"Loaded dataset: {dataset.n_users} users, {dataset.n_items} items, "
                f"{len(dataset.interactions)} interactions")
    
    # Filter dataset if needed
    if config['data']['min_interactions'] > 0:
        dataset = dataset.filter_by_min_interactions(config['data']['min_interactions'])
    
    # Split data
    train_interactions, val_interactions, test_interactions = split_data(
        dataset.interactions,
        train_ratio=config['data']['train_split'],
        val_ratio=config['data']['val_split'],
        test_ratio=config['data']['test_split'],
        seed=args.seed
    )
    
    # Train models
    models = {}
    
    # Factorization Machine
    if 'factorization_machine' in config.get('models', {}):
        fm_model = train_factorization_machine(train_interactions, val_interactions, config)
        models['factorization_machine'] = fm_model
    
    # Baseline models
    baseline_models = train_baseline_models(train_interactions, config)
    models.update(baseline_models)
    
    # Evaluate models
    results = evaluate_models(
        models=models,
        test_interactions=test_interactions,
        train_interactions=train_interactions,
        items=dataset.items,
        k_values=config['evaluation']['k_values']
    )
    
    # Save results
    output_dir = Path(args.output_dir)
    save_results(results, models, output_dir, config)
    
    # Print summary
    logger.info("Training completed!")
    logger.info("Model Performance Summary:")
    for model_name, metrics in results.items():
        logger.info(f"{model_name}:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")


if __name__ == '__main__':
    main()
