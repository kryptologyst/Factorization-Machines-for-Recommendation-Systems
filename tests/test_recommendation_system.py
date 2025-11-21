"""Unit tests for the recommendation system."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import tempfile
import shutil
from pathlib import Path

from src.data import RecommendationDataset, generate_synthetic_dataset
from src.models.factorization_machine import FactorizationMachine
from src.models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import evaluate_model, RecommendationMetrics
from src.utils import set_seed, load_config, save_config


class TestRecommendationDataset(unittest.TestCase):
    """Test cases for RecommendationDataset."""
    
    def setUp(self):
        """Set up test data."""
        self.interactions = [
            (0, 0, 5.0),
            (0, 1, 4.0),
            (1, 0, 3.0),
            (1, 2, 5.0),
            (2, 1, 4.0),
            (2, 2, 3.0)
        ]
        
        self.items = {
            0: {'title': 'Item 0', 'category': 'Action'},
            1: {'title': 'Item 1', 'category': 'Comedy'},
            2: {'title': 'Item 2', 'category': 'Drama'}
        }
        
        self.users = {
            0: {'age': 25, 'gender': 'M'},
            1: {'age': 30, 'gender': 'F'},
            2: {'age': 35, 'gender': 'M'}
        }
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        dataset = RecommendationDataset(self.interactions, self.items, self.users)
        
        self.assertEqual(dataset.n_users, 3)
        self.assertEqual(dataset.n_items, 3)
        self.assertEqual(len(dataset.interactions), 6)
        self.assertEqual(len(dataset.items), 3)
        self.assertEqual(len(dataset.users), 3)
    
    def test_get_user_interactions(self):
        """Test getting user interactions."""
        dataset = RecommendationDataset(self.interactions, self.items, self.users)
        
        user_interactions = dataset.get_user_interactions(0)
        expected = [(0, 5.0), (1, 4.0)]
        
        self.assertEqual(len(user_interactions), 2)
        self.assertEqual(user_interactions, expected)
    
    def test_get_item_interactions(self):
        """Test getting item interactions."""
        dataset = RecommendationDataset(self.interactions, self.items, self.users)
        
        item_interactions = dataset.get_item_interactions(0)
        expected = [(0, 5.0), (1, 3.0)]
        
        self.assertEqual(len(item_interactions), 2)
        self.assertEqual(item_interactions, expected)
    
    def test_get_sparsity(self):
        """Test sparsity calculation."""
        dataset = RecommendationDataset(self.interactions, self.items, self.users)
        
        sparsity = dataset.get_sparsity()
        expected = 1.0 - (6 / (3 * 3))  # 6 interactions out of 9 possible
        
        self.assertAlmostEqual(sparsity, expected, places=5)
    
    def test_filter_by_min_interactions(self):
        """Test filtering by minimum interactions."""
        dataset = RecommendationDataset(self.interactions, self.items, self.users)
        
        filtered_dataset = dataset.filter_by_min_interactions(min_interactions=2)
        
        # All users and items should be kept since they all have >= 2 interactions
        self.assertEqual(filtered_dataset.n_users, 3)
        self.assertEqual(filtered_dataset.n_items, 3)
        self.assertEqual(len(filtered_dataset.interactions), 6)


class TestFactorizationMachine(unittest.TestCase):
    """Test cases for FactorizationMachine."""
    
    def setUp(self):
        """Set up test data."""
        set_seed(42)
        
        self.n_features = 10
        self.model = FactorizationMachine(
            n_features=self.n_features,
            latent_dim=5,
            learning_rate=0.01,
            reg_param=0.01,
            epochs=10,
            random_state=42
        )
        
        # Create simple training data
        self.X_train = [(0, 1), (1, 2), (2, 0)]
        self.y_train = [5.0, 4.0, 3.0]
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertEqual(self.model.n_features, self.n_features)
        self.assertEqual(self.model.latent_dim, 5)
        self.assertEqual(self.model.learning_rate, 0.01)
        self.assertEqual(self.model.reg_param, 0.01)
        self.assertEqual(self.model.epochs, 10)
    
    def test_predict(self):
        """Test prediction functionality."""
        predictions = self.model.predict(self.X_train)
        
        self.assertEqual(len(predictions), len(self.X_train))
        self.assertTrue(all(isinstance(p, float) for p in predictions))
    
    def test_fit(self):
        """Test model training."""
        # Train the model
        self.model.fit(self.X_train, self.y_train)
        
        # Check that training losses were recorded
        self.assertTrue(len(self.model.train_losses) > 0)
        
        # Check that predictions are reasonable after training
        predictions = self.model.predict(self.X_train)
        self.assertTrue(all(isinstance(p, float) for p in predictions))
    
    def test_recommend(self):
        """Test recommendation functionality."""
        # Train the model first
        self.model.fit(self.X_train, self.y_train)
        
        # Get recommendations
        recommendations = self.model.recommend(0, top_k=3)
        
        self.assertEqual(len(recommendations), 3)
        self.assertTrue(all(isinstance(item_id, int) for item_id, _ in recommendations))
        self.assertTrue(all(isinstance(score, float) for _, score in recommendations))


class TestBaselineModels(unittest.TestCase):
    """Test cases for baseline models."""
    
    def setUp(self):
        """Set up test data."""
        set_seed(42)
        
        self.interactions = [
            (0, 0, 5.0),
            (0, 1, 4.0),
            (1, 0, 3.0),
            (1, 2, 5.0),
            (2, 1, 4.0),
            (2, 2, 3.0)
        ]
    
    def test_popularity_recommender(self):
        """Test PopularityRecommender."""
        model = PopularityRecommender()
        model.fit(self.interactions)
        
        # Test recommendation
        recommendations = model.recommend(0, top_k=2)
        self.assertEqual(len(recommendations), 2)
        
        # Test prediction
        predictions = model.predict([(0, 0), (1, 1)])
        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(p == 1.0 for p in predictions))
    
    def test_user_knn_recommender(self):
        """Test UserKNNRecommender."""
        model = UserKNNRecommender(k=2)
        model.fit(self.interactions)
        
        # Test recommendation
        recommendations = model.recommend(0, top_k=2)
        self.assertLessEqual(len(recommendations), 2)
        
        # Test prediction
        predictions = model.predict([(0, 2), (1, 1)])
        self.assertEqual(len(predictions), 2)
    
    def test_item_knn_recommender(self):
        """Test ItemKNNRecommender."""
        model = ItemKNNRecommender(k=2)
        model.fit(self.interactions)
        
        # Test recommendation
        recommendations = model.recommend(0, top_k=2)
        self.assertLessEqual(len(recommendations), 2)
        
        # Test prediction
        predictions = model.predict([(0, 2), (1, 1)])
        self.assertEqual(len(predictions), 2)
        
        # Test similar items
        similar_items = model.get_similar_items(0, top_k=2)
        self.assertLessEqual(len(similar_items), 2)


class TestEvaluationMetrics(unittest.TestCase):
    """Test cases for evaluation metrics."""
    
    def setUp(self):
        """Set up test data."""
        set_seed(42)
        
        self.train_interactions = [
            (0, 0, 5.0),
            (0, 1, 4.0),
            (1, 0, 3.0),
            (1, 2, 5.0),
            (2, 1, 4.0),
            (2, 2, 3.0)
        ]
        
        self.test_interactions = [
            (0, 2, 4.0),
            (1, 1, 3.0),
            (2, 0, 5.0)
        ]
        
        self.items = {
            0: {'title': 'Item 0', 'category': 'Action'},
            1: {'title': 'Item 1', 'category': 'Comedy'},
            2: {'title': 'Item 2', 'category': 'Drama'}
        }
    
    def test_recommendation_metrics_initialization(self):
        """Test RecommendationMetrics initialization."""
        metrics = RecommendationMetrics(k_values=[5, 10])
        
        self.assertEqual(metrics.k_values, [5, 10])
    
    def test_evaluate_model_with_popularity(self):
        """Test model evaluation with PopularityRecommender."""
        model = PopularityRecommender()
        model.fit(self.train_interactions)
        
        metrics = evaluate_model(
            model=model,
            test_interactions=self.test_interactions,
            train_interactions=self.train_interactions,
            items=self.items,
            k_values=[5, 10]
        )
        
        # Check that metrics were calculated
        self.assertIsInstance(metrics, dict)
        self.assertTrue(len(metrics) > 0)
        
        # Check for key metrics
        expected_metrics = ['precision@5', 'recall@5', 'ndcg@5', 'precision@10', 'recall@10', 'ndcg@10']
        for metric in expected_metrics:
            self.assertIn(metric, metrics)
            self.assertIsInstance(metrics[metric], float)


class TestUtils(unittest.TestCase):
    """Test cases for utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        # This is a basic test - in practice, you'd test that random numbers are reproducible
        set_seed(42)
        # No exception should be raised
        self.assertTrue(True)
    
    def test_config_loading_saving(self):
        """Test configuration loading and saving."""
        test_config = {
            'model': {'name': 'test', 'param': 1.0},
            'data': {'split': 0.8}
        }
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            # Test saving
            save_config(test_config, temp_path)
            
            # Test loading
            loaded_config = load_config(temp_path)
            
            self.assertEqual(loaded_config, test_config)
            
        finally:
            # Clean up
            Path(temp_path).unlink()


class TestDataGeneration(unittest.TestCase):
    """Test cases for data generation."""
    
    def test_generate_synthetic_dataset(self):
        """Test synthetic dataset generation."""
        dataset = generate_synthetic_dataset(
            n_users=10,
            n_items=5,
            n_interactions=20,
            seed=42
        )
        
        self.assertEqual(dataset.n_users, 10)
        self.assertEqual(dataset.n_items, 5)
        self.assertEqual(len(dataset.interactions), 20)
        self.assertTrue(len(dataset.items) > 0)
        self.assertTrue(len(dataset.users) > 0)
        
        # Check that all interactions are within bounds
        for user_id, item_id, rating in dataset.interactions:
            self.assertGreaterEqual(user_id, 0)
            self.assertLess(user_id, 10)
            self.assertGreaterEqual(item_id, 0)
            self.assertLess(item_id, 5)
            self.assertGreaterEqual(rating, 1.0)
            self.assertLessEqual(rating, 5.0)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestRecommendationDataset,
        TestFactorizationMachine,
        TestBaselineModels,
        TestEvaluationMetrics,
        TestUtils,
        TestDataGeneration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Exit with appropriate code
    exit(0 if result.wasSuccessful() else 1)
