"""Evaluation metrics for recommendation systems."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)


class RecommendationMetrics:
    """Comprehensive evaluation metrics for recommendation systems."""
    
    def __init__(self, k_values: List[int] = [5, 10, 20]):
        """Initialize metrics calculator.
        
        Args:
            k_values: List of k values for ranking metrics.
        """
        self.k_values = k_values
    
    def evaluate_model(
        self,
        model,
        test_interactions: List[Tuple[int, int, float]],
        train_interactions: Optional[List[Tuple[int, int, float]]] = None,
        items: Optional[Dict] = None
    ) -> Dict[str, float]:
        """Evaluate a recommendation model.
        
        Args:
            model: Trained recommendation model.
            test_interactions: Test set interactions.
            train_interactions: Training set interactions (for coverage/novelty).
            items: Item metadata (for diversity).
            
        Returns:
            Dictionary of metric values.
        """
        metrics = {}
        
        # Rating prediction metrics
        if hasattr(model, 'predict'):
            rating_metrics = self._evaluate_rating_predictions(model, test_interactions)
            metrics.update(rating_metrics)
        
        # Ranking metrics
        ranking_metrics = self._evaluate_ranking(model, test_interactions, train_interactions)
        metrics.update(ranking_metrics)
        
        # Diversity metrics
        if train_interactions is not None:
            diversity_metrics = self._evaluate_diversity(model, test_interactions, train_interactions, items)
            metrics.update(diversity_metrics)
        
        return metrics
    
    def _evaluate_rating_predictions(
        self,
        model,
        test_interactions: List[Tuple[int, int, float]]
    ) -> Dict[str, float]:
        """Evaluate rating prediction accuracy.
        
        Args:
            model: Trained model.
            test_interactions: Test interactions.
            
        Returns:
            Dictionary of rating metrics.
        """
        # Prepare data
        X_test = [(user_id, item_id) for user_id, item_id, _ in test_interactions]
        y_test = [rating for _, _, rating in test_interactions]
        
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae
        }
    
    def _evaluate_ranking(
        self,
        model,
        test_interactions: List[Tuple[int, int, float]],
        train_interactions: Optional[List[Tuple[int, int, float]]] = None
    ) -> Dict[str, float]:
        """Evaluate ranking performance.
        
        Args:
            model: Trained model.
            test_interactions: Test interactions.
            train_interactions: Training interactions (for negative sampling).
            
        Returns:
            Dictionary of ranking metrics.
        """
        # Group interactions by user
        user_interactions = {}
        for user_id, item_id, rating in test_interactions:
            if user_id not in user_interactions:
                user_interactions[user_id] = []
            user_interactions[user_id].append((item_id, rating))
        
        # Get all items for negative sampling
        all_items = set()
        for _, item_id, _ in test_interactions:
            all_items.add(item_id)
        if train_interactions:
            for _, item_id, _ in train_interactions:
                all_items.add(item_id)
        
        all_items = list(all_items)
        
        # Calculate metrics for each k
        metrics = {}
        for k in self.k_values:
            precisions = []
            recalls = []
            ndcgs = []
            maps = []
            hit_rates = []
            
            for user_id, interactions in user_interactions.items():
                # Get positive items
                positive_items = set(item_id for item_id, rating in interactions if rating >= 4.0)
                
                if len(positive_items) == 0:
                    continue
                
                # Get recommendations
                recommendations = model.recommend(user_id, all_items, top_k=k)
                recommended_items = [item_id for item_id, _ in recommendations]
                
                # Calculate metrics
                precision = self._precision_at_k(recommended_items, positive_items, k)
                recall = self._recall_at_k(recommended_items, positive_items, k)
                ndcg = self._ndcg_at_k(recommended_items, positive_items, k)
                map_score = self._map_at_k(recommended_items, positive_items, k)
                hit_rate = self._hit_rate_at_k(recommended_items, positive_items, k)
                
                precisions.append(precision)
                recalls.append(recall)
                ndcgs.append(ndcg)
                maps.append(map_score)
                hit_rates.append(hit_rate)
            
            # Average metrics
            metrics[f'precision@{k}'] = np.mean(precisions) if precisions else 0.0
            metrics[f'recall@{k}'] = np.mean(recalls) if recalls else 0.0
            metrics[f'ndcg@{k}'] = np.mean(ndcgs) if ndcgs else 0.0
            metrics[f'map@{k}'] = np.mean(maps) if maps else 0.0
            metrics[f'hitrate@{k}'] = np.mean(hit_rates) if hit_rates else 0.0
        
        return metrics
    
    def _evaluate_diversity(
        self,
        model,
        test_interactions: List[Tuple[int, int, float]],
        train_interactions: List[Tuple[int, int, float]],
        items: Optional[Dict] = None
    ) -> Dict[str, float]:
        """Evaluate diversity metrics.
        
        Args:
            model: Trained model.
            test_interactions: Test interactions.
            train_interactions: Training interactions.
            items: Item metadata.
            
        Returns:
            Dictionary of diversity metrics.
        """
        # Get all items
        all_items = set()
        for _, item_id, _ in test_interactions:
            all_items.add(item_id)
        for _, item_id, _ in train_interactions:
            all_items.add(item_id)
        all_items = list(all_items)
        
        # Get recommendations for all users
        user_recommendations = {}
        for user_id, _, _ in test_interactions:
            recommendations = model.recommend(user_id, all_items, top_k=20)
            user_recommendations[user_id] = [item_id for item_id, _ in recommendations]
        
        # Calculate diversity metrics
        coverage = self._calculate_coverage(user_recommendations, all_items)
        novelty = self._calculate_novelty(user_recommendations, train_interactions)
        diversity = self._calculate_diversity(user_recommendations, items)
        
        return {
            'coverage': coverage,
            'novelty': novelty,
            'diversity': diversity
        }
    
    def _precision_at_k(self, recommended: List[int], relevant: set, k: int) -> float:
        """Calculate Precision@K."""
        recommended_k = recommended[:k]
        relevant_recommended = len(set(recommended_k) & relevant)
        return relevant_recommended / k if k > 0 else 0.0
    
    def _recall_at_k(self, recommended: List[int], relevant: set, k: int) -> float:
        """Calculate Recall@K."""
        recommended_k = recommended[:k]
        relevant_recommended = len(set(recommended_k) & relevant)
        return relevant_recommended / len(relevant) if len(relevant) > 0 else 0.0
    
    def _ndcg_at_k(self, recommended: List[int], relevant: set, k: int) -> float:
        """Calculate NDCG@K."""
        recommended_k = recommended[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(recommended_k):
            if item in relevant:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        for i in range(min(k, len(relevant))):
            idcg += 1.0 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def _map_at_k(self, recommended: List[int], relevant: set, k: int) -> float:
        """Calculate MAP@K."""
        recommended_k = recommended[:k]
        
        if len(relevant) == 0:
            return 0.0
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, item in enumerate(recommended_k):
            if item in relevant:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / len(relevant)
    
    def _hit_rate_at_k(self, recommended: List[int], relevant: set, k: int) -> float:
        """Calculate Hit Rate@K."""
        recommended_k = recommended[:k]
        return 1.0 if len(set(recommended_k) & relevant) > 0 else 0.0
    
    def _calculate_coverage(self, user_recommendations: Dict[int, List[int]], all_items: List[int]) -> float:
        """Calculate catalog coverage."""
        recommended_items = set()
        for recommendations in user_recommendations.values():
            recommended_items.update(recommendations)
        
        return len(recommended_items) / len(all_items)
    
    def _calculate_novelty(self, user_recommendations: Dict[int, List[int]], train_interactions: List[Tuple[int, int, float]]) -> float:
        """Calculate average novelty of recommendations."""
        # Count item popularity in training set
        item_counts = {}
        for _, item_id, _ in train_interactions:
            item_counts[item_id] = item_counts.get(item_id, 0) + 1
        
        total_interactions = len(train_interactions)
        
        # Calculate novelty for each user's recommendations
        novelties = []
        for recommendations in user_recommendations.values():
            user_novelty = 0.0
            for item_id in recommendations:
                popularity = item_counts.get(item_id, 0) / total_interactions
                user_novelty += -np.log2(popularity + 1e-8)  # Avoid log(0)
            
            if len(recommendations) > 0:
                novelties.append(user_novelty / len(recommendations))
        
        return np.mean(novelties) if novelties else 0.0
    
    def _calculate_diversity(self, user_recommendations: Dict[int, List[int]], items: Optional[Dict] = None) -> float:
        """Calculate intra-list diversity."""
        if items is None:
            # Use simple cosine similarity based on item IDs
            return self._calculate_diversity_simple(user_recommendations)
        else:
            # Use item features for diversity calculation
            return self._calculate_diversity_features(user_recommendations, items)
    
    def _calculate_diversity_simple(self, user_recommendations: Dict[int, List[int]]) -> float:
        """Calculate diversity using simple item ID similarity."""
        diversities = []
        
        for recommendations in user_recommendations.values():
            if len(recommendations) < 2:
                continue
            
            # Calculate pairwise similarities (inverse of distance)
            similarities = []
            for i in range(len(recommendations)):
                for j in range(i + 1, len(recommendations)):
                    # Simple similarity based on item ID difference
                    similarity = 1.0 / (1.0 + abs(recommendations[i] - recommendations[j]))
                    similarities.append(similarity)
            
            if similarities:
                diversity = 1.0 - np.mean(similarities)
                diversities.append(diversity)
        
        return np.mean(diversities) if diversities else 0.0
    
    def _calculate_diversity_features(self, user_recommendations: Dict[int, List[int]], items: Dict) -> float:
        """Calculate diversity using item features."""
        # This is a simplified version - in practice, you'd use proper feature vectors
        diversities = []
        
        for recommendations in user_recommendations.values():
            if len(recommendations) < 2:
                continue
            
            # Calculate diversity based on item categories
            categories = []
            for item_id in recommendations:
                if item_id in items and 'category' in items[item_id]:
                    categories.append(items[item_id]['category'])
            
            if len(set(categories)) > 1:
                diversity = len(set(categories)) / len(categories)
                diversities.append(diversity)
        
        return np.mean(diversities) if diversities else 0.0


def evaluate_model(
    model,
    test_interactions: List[Tuple[int, int, float]],
    train_interactions: Optional[List[Tuple[int, int, float]]] = None,
    items: Optional[Dict] = None,
    k_values: List[int] = [5, 10, 20]
) -> Dict[str, float]:
    """Convenience function to evaluate a model.
    
    Args:
        model: Trained recommendation model.
        test_interactions: Test set interactions.
        train_interactions: Training set interactions (optional).
        items: Item metadata (optional).
        k_values: List of k values for ranking metrics.
        
    Returns:
        Dictionary of metric values.
    """
    metrics_calculator = RecommendationMetrics(k_values)
    return metrics_calculator.evaluate_model(model, test_interactions, train_interactions, items)
