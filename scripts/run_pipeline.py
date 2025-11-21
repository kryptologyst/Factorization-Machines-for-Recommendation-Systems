#!/usr/bin/env python3
"""Main script to run the complete recommendation system pipeline."""

import argparse
import logging
from pathlib import Path

from src.data import RecommendationDataset, generate_synthetic_dataset
from src.experiments import ExperimentRunner
from src.visualization import RecommendationVisualizer
from src.utils import set_seed, ensure_dir

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main pipeline function."""
    parser = argparse.ArgumentParser(description='Run complete recommendation system pipeline')
    parser.add_argument('--config', type=str, default='configs/experiment.yaml', help='Experiment config file')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--generate_data', action='store_true', help='Generate synthetic data')
    parser.add_argument('--n_users', type=int, default=1000, help='Number of users for data generation')
    parser.add_argument('--n_items', type=int, default=500, help='Number of items for data generation')
    parser.add_argument('--n_interactions', type=int, default=10000, help='Number of interactions for data generation')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    
    logger.info("Starting complete recommendation system pipeline...")
    
    # Generate data if requested
    if args.generate_data:
        logger.info("Generating synthetic dataset...")
        dataset = generate_synthetic_dataset(
            n_users=args.n_users,
            n_items=args.n_items,
            n_interactions=args.n_interactions,
            seed=args.seed
        )
        
        # Save dataset
        data_dir = Path(args.data_dir)
        ensure_dir(data_dir)
        dataset.save_to_csv(
            data_dir / 'interactions.csv',
            data_dir / 'items.csv',
            data_dir / 'users.csv'
        )
        logger.info(f"Dataset saved to {data_dir}")
    else:
        # Load existing dataset
        logger.info("Loading existing dataset...")
        data_dir = Path(args.data_dir)
        dataset = RecommendationDataset.load_from_csv(
            interactions_path=data_dir / 'interactions.csv',
            items_path=data_dir / 'items.csv',
            users_path=data_dir / 'users.csv'
        )
    
    logger.info(f"Dataset loaded: {dataset.n_users} users, {dataset.n_items} items, "
                f"{len(dataset.interactions)} interactions")
    
    # Run experiments
    logger.info("Running experiments...")
    runner = ExperimentRunner(args.config)
    results = runner.run_all_experiments(dataset, str(output_dir / 'experiments'))
    
    # Generate leaderboard
    leaderboard = runner.generate_leaderboard()
    logger.info("Model Leaderboard:")
    print(leaderboard.to_string(index=False))
    
    # Create visualizations
    logger.info("Creating visualizations...")
    visualizer = RecommendationVisualizer(str(output_dir / 'plots'))
    
    # Load results for visualization
    import pandas as pd
    results_df = pd.read_csv(output_dir / 'experiments' / 'experiment_results.csv')
    
    # Load models for visualization
    import pickle
    models = {}
    models_path = Path('models')
    
    model_files = {
        'factorization_machine': 'factorization_machine_model.pkl',
        'popularity': 'popularity_model.pkl',
        'user_knn': 'user_knn_model.pkl',
        'item_knn': 'item_knn_model.pkl'
    }
    
    for model_name, filename in model_files.items():
        model_path = models_path / filename
        if model_path.exists():
            with open(model_path, 'rb') as f:
                models[model_name] = pickle.load(f)
    
    # Create comprehensive report
    visualizer.create_comprehensive_report(results_df, dataset, models)
    
    logger.info("Pipeline completed successfully!")
    logger.info(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()
