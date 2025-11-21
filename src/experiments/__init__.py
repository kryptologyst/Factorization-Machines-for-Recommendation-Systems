"""Experiment runner for comprehensive model evaluation and comparison."""

import logging
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data import RecommendationDataset
from src.models.factorization_machine import FactorizationMachine
from src.models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import evaluate_model
from src.utils import load_config, save_config, set_seed, ensure_dir

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Comprehensive experiment runner for recommendation models."""
    
    def __init__(self, config_path: str):
        """Initialize experiment runner.
        
        Args:
            config_path: Path to experiment configuration file.
        """
        self.config = load_config(config_path)
        self.results = []
        
        # Set random seed
        set_seed(self.config['experiment']['seed'])
        
        logger.info(f"Experiment runner initialized: {self.config['experiment']['name']}")
    
    def run_all_experiments(
        self,
        dataset: RecommendationDataset,
        output_dir: str = "experiments"
    ) -> List[Dict[str, Any]]:
        """Run all experiments defined in configuration.
        
        Args:
            dataset: Dataset to use for experiments.
            output_dir: Output directory for results.
            
        Returns:
            List of experiment results.
        """
        logger.info("Starting comprehensive experiments...")
        
        # Split data
        train_interactions, val_interactions, test_interactions = self._split_data(dataset)
        
        # Run experiments for each model configuration
        for model_name, model_config in self.config['models'].items():
            logger.info(f"Running experiments for {model_name}...")
            
            if model_name == 'factorization_machine':
                self._run_fm_experiments(
                    model_name, model_config, train_interactions, 
                    val_interactions, test_interactions, dataset
                )
            elif model_name == 'user_knn':
                self._run_knn_experiments(
                    model_name, model_config, train_interactions, 
                    test_interactions, dataset, UserKNNRecommender
                )
            elif model_name == 'item_knn':
                self._run_knn_experiments(
                    model_name, model_config, train_interactions, 
                    test_interactions, dataset, ItemKNNRecommender
                )
            elif model_name == 'popularity':
                self._run_popularity_experiments(
                    model_name, train_interactions, test_interactions, dataset
                )
        
        # Save results
        self._save_results(output_dir)
        
        logger.info(f"Experiments completed. {len(self.results)} configurations tested.")
        return self.results
    
    def _split_data(
        self, 
        dataset: RecommendationDataset
    ) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
        """Split dataset into train/val/test sets.
        
        Args:
            dataset: Dataset to split.
            
        Returns:
            Tuple of (train, val, test) interaction lists.
        """
        # Convert to DataFrame for easier handling
        df = pd.DataFrame(dataset.interactions, columns=['user_id', 'item_id', 'rating'])
        
        # Split by users
        unique_users = df['user_id'].unique()
        train_users, temp_users = np.split(
            np.random.permutation(unique_users),
            [int(len(unique_users) * self.config['data']['train_split'])]
        )
        
        val_users, test_users = np.split(
            temp_users,
            [int(len(temp_users) * self.config['data']['val_split'] / 
                 (self.config['data']['val_split'] + self.config['data']['test_split']))]
        )
        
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
    
    def _run_fm_experiments(
        self,
        model_name: str,
        model_config: Dict,
        train_interactions: List[Tuple[int, int, float]],
        val_interactions: List[Tuple[int, int, float]],
        test_interactions: List[Tuple[int, int, float]],
        dataset: RecommendationDataset
    ) -> None:
        """Run Factorization Machine experiments.
        
        Args:
            model_name: Name of the model.
            model_config: Model configuration.
            train_interactions: Training interactions.
            val_interactions: Validation interactions.
            test_interactions: Test interactions.
            dataset: Dataset object.
        """
        # Get parameter combinations
        param_combinations = list(itertools.product(
            model_config['latent_dim'],
            model_config['learning_rate'],
            model_config['reg_param']
        ))
        
        logger.info(f"Testing {len(param_combinations)} FM configurations...")
        
        for latent_dim, learning_rate, reg_param in tqdm(param_combinations):
            try:
                # Get dimensions
                n_users = max(u for u, _, _ in train_interactions) + 1
                n_items = max(i for _, i, _ in train_interactions) + 1
                n_features = n_users + n_items
                
                # Initialize model
                model = FactorizationMachine(
                    n_features=n_features,
                    latent_dim=latent_dim,
                    learning_rate=learning_rate,
                    reg_param=reg_param,
                    epochs=100,
                    random_state=self.config['experiment']['seed']
                )
                
                # Prepare training data
                X_train = [(user_id, item_id) for user_id, item_id, _ in train_interactions]
                y_train = [rating for _, _, rating in train_interactions]
                
                X_val = [(user_id, item_id) for user_id, item_id, _ in val_interactions]
                y_val = [rating for _, _, rating in val_interactions]
                
                # Train model
                model.fit(X_train, y_train, X_val, y_val)
                
                # Evaluate
                metrics = evaluate_model(
                    model=model,
                    test_interactions=test_interactions,
                    train_interactions=train_interactions,
                    items=dataset.items,
                    k_values=self.config['evaluation']['k_values']
                )
                
                # Store results
                result = {
                    'model': model_name,
                    'latent_dim': latent_dim,
                    'learning_rate': learning_rate,
                    'reg_param': reg_param,
                    **metrics
                }
                self.results.append(result)
                
            except Exception as e:
                logger.error(f"Error in FM experiment {latent_dim}, {learning_rate}, {reg_param}: {e}")
    
    def _run_knn_experiments(
        self,
        model_name: str,
        model_config: Dict,
        train_interactions: List[Tuple[int, int, float]],
        test_interactions: List[Tuple[int, int, float]],
        dataset: RecommendationDataset,
        model_class
    ) -> None:
        """Run k-NN experiments.
        
        Args:
            model_name: Name of the model.
            model_config: Model configuration.
            train_interactions: Training interactions.
            test_interactions: Test interactions.
            dataset: Dataset object.
            model_class: Model class to instantiate.
        """
        # Get parameter combinations
        param_combinations = list(itertools.product(
            model_config['k'],
            model_config['similarity']
        ))
        
        logger.info(f"Testing {len(param_combinations)} {model_name} configurations...")
        
        for k, similarity in tqdm(param_combinations):
            try:
                # Initialize model
                model = model_class(k=k, similarity=similarity)
                
                # Train model
                model.fit(train_interactions)
                
                # Evaluate
                metrics = evaluate_model(
                    model=model,
                    test_interactions=test_interactions,
                    train_interactions=train_interactions,
                    items=dataset.items,
                    k_values=self.config['evaluation']['k_values']
                )
                
                # Store results
                result = {
                    'model': model_name,
                    'k': k,
                    'similarity': similarity,
                    **metrics
                }
                self.results.append(result)
                
            except Exception as e:
                logger.error(f"Error in {model_name} experiment {k}, {similarity}: {e}")
    
    def _run_popularity_experiments(
        self,
        model_name: str,
        train_interactions: List[Tuple[int, int, float]],
        test_interactions: List[Tuple[int, int, float]],
        dataset: RecommendationDataset
    ) -> None:
        """Run popularity experiments.
        
        Args:
            model_name: Name of the model.
            train_interactions: Training interactions.
            test_interactions: Test interactions.
            dataset: Dataset object.
        """
        logger.info(f"Testing {model_name}...")
        
        try:
            # Initialize model
            model = PopularityRecommender()
            
            # Train model
            model.fit(train_interactions)
            
            # Evaluate
            metrics = evaluate_model(
                model=model,
                test_interactions=test_interactions,
                train_interactions=train_interactions,
                items=dataset.items,
                k_values=self.config['evaluation']['k_values']
            )
            
            # Store results
            result = {
                'model': model_name,
                **metrics
            }
            self.results.append(result)
            
        except Exception as e:
            logger.error(f"Error in {model_name} experiment: {e}")
    
    def _save_results(self, output_dir: str) -> None:
        """Save experiment results.
        
        Args:
            output_dir: Output directory.
        """
        ensure_dir(output_dir)
        
        # Convert results to DataFrame
        results_df = pd.DataFrame(self.results)
        
        # Save results
        results_path = Path(output_dir) / 'experiment_results.csv'
        results_df.to_csv(results_path, index=False)
        
        # Save configuration
        config_path = Path(output_dir) / 'experiment_config.yaml'
        save_config(self.config, config_path)
        
        logger.info(f"Results saved to {output_dir}")
    
    def generate_leaderboard(self, results: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
        """Generate model leaderboard.
        
        Args:
            results: Optional results list (uses self.results if None).
            
        Returns:
            Leaderboard DataFrame.
        """
        if results is None:
            results = self.results
        
        if not results:
            logger.warning("No results available for leaderboard")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Select key metrics for leaderboard
        key_metrics = ['ndcg@10', 'precision@10', 'recall@10', 'map@10', 'hitrate@10']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if not available_metrics:
            logger.warning("No key metrics found for leaderboard")
            return df
        
        # Create leaderboard
        leaderboard_cols = ['model'] + available_metrics
        
        # Group by model and get best performance
        leaderboard = df.groupby('model')[available_metrics].max().reset_index()
        
        # Sort by NDCG@10 if available, otherwise by first available metric
        sort_metric = 'ndcg@10' if 'ndcg@10' in available_metrics else available_metrics[0]
        leaderboard = leaderboard.sort_values(sort_metric, ascending=False)
        
        return leaderboard
    
    def generate_ablation_study(self, model_name: str) -> pd.DataFrame:
        """Generate ablation study for a specific model.
        
        Args:
            model_name: Name of the model to analyze.
            
        Returns:
            Ablation study DataFrame.
        """
        # Filter results for the model
        model_results = [r for r in self.results if r['model'] == model_name]
        
        if not model_results:
            logger.warning(f"No results found for model {model_name}")
            return pd.DataFrame()
        
        df = pd.DataFrame(model_results)
        
        # Select key metrics
        key_metrics = ['ndcg@10', 'precision@10', 'recall@10']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if not available_metrics:
            return df
        
        # Create ablation study
        ablation_cols = [col for col in df.columns if col not in available_metrics + ['model']]
        ablation_cols = ['model'] + ablation_cols + available_metrics
        
        ablation_df = df[ablation_cols].copy()
        
        # Sort by best performance
        sort_metric = available_metrics[0]
        ablation_df = ablation_df.sort_values(sort_metric, ascending=False)
        
        return ablation_df


def main():
    """Main function for running experiments."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run recommendation system experiments')
    parser.add_argument('--config', type=str, default='configs/experiment.yaml', help='Experiment config file')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='experiments', help='Output directory')
    
    args = parser.parse_args()
    
    # Load dataset
    from src.data import RecommendationDataset
    dataset = RecommendationDataset.load_from_csv(
        interactions_path=Path(args.data_dir) / 'interactions.csv',
        items_path=Path(args.data_dir) / 'items.csv',
        users_path=Path(args.data_dir) / 'users.csv'
    )
    
    logger.info(f"Loaded dataset: {dataset.n_users} users, {dataset.n_items} items, "
                f"{len(dataset.interactions)} interactions")
    
    # Run experiments
    runner = ExperimentRunner(args.config)
    results = runner.run_all_experiments(dataset, args.output_dir)
    
    # Generate leaderboard
    leaderboard = runner.generate_leaderboard()
    print("\nModel Leaderboard:")
    print(leaderboard.to_string(index=False))
    
    # Generate ablation studies
    for model_name in ['factorization_machine', 'user_knn', 'item_knn']:
        ablation = runner.generate_ablation_study(model_name)
        if not ablation.empty:
            print(f"\n{model_name.title()} Ablation Study:")
            print(ablation.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
