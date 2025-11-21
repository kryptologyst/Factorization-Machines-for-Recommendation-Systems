"""Baseline recommendation models for comparison."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from ..utils import get_popular_items

logger = logging.getLogger(__name__)


class PopularityRecommender:
    """Popularity-based recommender system.
    
    Recommends the most popular items globally based on interaction frequency.
    """
    
    def __init__(self, top_k: int = 100):
        """Initialize popularity recommender.
        
        Args:
            top_k: Number of most popular items to consider.
        """
        self.top_k = top_k
        self.popular_items = []
        self.n_items = 0
    
    def fit(self, interactions: List[Tuple[int, int, float]]) -> "PopularityRecommender":
        """Train the popularity model.
        
        Args:
            interactions: List of (user_id, item_id, rating) tuples.
            
        Returns:
            Self.
        """
        # Get number of items
        self.n_items = max(i for _, i, _ in interactions) + 1
        
        # Get popular items
        self.popular_items = get_popular_items(interactions, self.n_items, self.top_k)
        
        logger.info(f"Popularity model trained on {len(interactions)} interactions, "
                   f"{self.n_items} items")
        
        return self
    
    def recommend(
        self,
        user_id: int,
        candidate_items: Optional[List[int]] = None,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Recommend items for a user.
        
        Args:
            user_id: User ID (ignored for popularity).
            candidate_items: Optional list of candidate items.
            top_k: Number of recommendations.
            
        Returns:
            List of (item_id, score) tuples.
        """
        if candidate_items is None:
            candidates = self.popular_items
        else:
            candidates = [item for item in self.popular_items if item in candidate_items]
        
        # Return top-k popular items with equal scores
        recommendations = [(item, 1.0) for item in candidates[:top_k]]
        return recommendations
    
    def predict(self, X: Union[List[Tuple[int, int]], np.ndarray]) -> np.ndarray:
        """Predict ratings for user-item pairs.
        
        Args:
            X: List of (user_id, item_id) tuples.
            
        Returns:
            Array of predicted ratings (all equal for popularity).
        """
        if isinstance(X, list):
            n_samples = len(X)
        else:
            n_samples = X.shape[0]
        
        # Return equal scores for all predictions
        return np.full(n_samples, 1.0)


class UserKNNRecommender:
    """User-based collaborative filtering using k-nearest neighbors."""
    
    def __init__(
        self,
        k: int = 20,
        similarity: str = "cosine",
        min_similarity: float = 0.0
    ):
        """Initialize user-kNN recommender.
        
        Args:
            k: Number of nearest neighbors.
            similarity: Similarity metric ("cosine" or "pearson").
            min_similarity: Minimum similarity threshold.
        """
        self.k = k
        self.similarity = similarity
        self.min_similarity = min_similarity
        self.user_item_matrix = None
        self.user_similarities = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, interactions: List[Tuple[int, int, float]]) -> "UserKNNRecommender":
        """Train the user-kNN model.
        
        Args:
            interactions: List of (user_id, item_id, rating) tuples.
            
        Returns:
            Self.
        """
        # Get dimensions
        self.n_users = max(u for u, _, _ in interactions) + 1
        self.n_items = max(i for _, i, _ in interactions) + 1
        
        # Create user-item matrix
        self.user_item_matrix = np.zeros((self.n_users, self.n_items))
        for user_id, item_id, rating in interactions:
            self.user_item_matrix[user_id, item_id] = rating
        
        # Compute user similarities
        self._compute_user_similarities()
        
        logger.info(f"User-kNN model trained: {self.n_users} users, {self.n_items} items")
        
        return self
    
    def _compute_user_similarities(self) -> None:
        """Compute user-user similarity matrix."""
        if self.similarity == "cosine":
            self.user_similarities = cosine_similarity(self.user_item_matrix)
        elif self.similarity == "pearson":
            # Pearson correlation
            self.user_similarities = np.corrcoef(self.user_item_matrix)
            # Handle NaN values
            self.user_similarities = np.nan_to_num(self.user_similarities, nan=0.0)
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity}")
        
        # Set diagonal to 0 (self-similarity)
        np.fill_diagonal(self.user_similarities, 0.0)
    
    def recommend(
        self,
        user_id: int,
        candidate_items: Optional[List[int]] = None,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Recommend items for a user.
        
        Args:
            user_id: User ID.
            candidate_items: Optional list of candidate items.
            top_k: Number of recommendations.
            
        Returns:
            List of (item_id, score) tuples.
        """
        if candidate_items is None:
            candidate_items = list(range(self.n_items))
        
        # Get user's ratings
        user_ratings = self.user_item_matrix[user_id]
        
        # Get similar users
        user_similarities = self.user_similarities[user_id]
        similar_users = np.argsort(user_similarities)[::-1][:self.k]
        
        # Compute predictions for candidate items
        predictions = []
        for item_id in candidate_items:
            if user_ratings[item_id] == 0:  # Only predict for unrated items
                score = self._predict_user_item(user_id, item_id, similar_users)
                predictions.append((item_id, score))
        
        # Sort by score and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
    
    def _predict_user_item(
        self,
        user_id: int,
        item_id: int,
        similar_users: np.ndarray
    ) -> float:
        """Predict rating for user-item pair using similar users.
        
        Args:
            user_id: User ID.
            item_id: Item ID.
            similar_users: Array of similar user indices.
            
        Returns:
            Predicted rating.
        """
        numerator = 0.0
        denominator = 0.0
        
        for similar_user in similar_users:
            similarity = self.user_similarities[user_id, similar_user]
            rating = self.user_item_matrix[similar_user, item_id]
            
            if rating > 0 and similarity > self.min_similarity:
                numerator += similarity * rating
                denominator += abs(similarity)
        
        if denominator > 0:
            return numerator / denominator
        else:
            return 0.0
    
    def predict(self, X: Union[List[Tuple[int, int]], np.ndarray]) -> np.ndarray:
        """Predict ratings for user-item pairs.
        
        Args:
            X: List of (user_id, item_id) tuples.
            
        Returns:
            Array of predicted ratings.
        """
        predictions = []
        
        for user_id, item_id in X:
            # Get similar users
            user_similarities = self.user_similarities[user_id]
            similar_users = np.argsort(user_similarities)[::-1][:self.k]
            
            # Predict rating
            score = self._predict_user_item(user_id, item_id, similar_users)
            predictions.append(score)
        
        return np.array(predictions)


class ItemKNNRecommender:
    """Item-based collaborative filtering using k-nearest neighbors."""
    
    def __init__(
        self,
        k: int = 20,
        similarity: str = "cosine",
        min_similarity: float = 0.0
    ):
        """Initialize item-kNN recommender.
        
        Args:
            k: Number of nearest neighbors.
            similarity: Similarity metric ("cosine" or "pearson").
            min_similarity: Minimum similarity threshold.
        """
        self.k = k
        self.similarity = similarity
        self.min_similarity = min_similarity
        self.user_item_matrix = None
        self.item_similarities = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, interactions: List[Tuple[int, int, float]]) -> "ItemKNNRecommender":
        """Train the item-kNN model.
        
        Args:
            interactions: List of (user_id, item_id, rating) tuples.
            
        Returns:
            Self.
        """
        # Get dimensions
        self.n_users = max(u for u, _, _ in interactions) + 1
        self.n_items = max(i for _, i, _ in interactions) + 1
        
        # Create user-item matrix
        self.user_item_matrix = np.zeros((self.n_users, self.n_items))
        for user_id, item_id, rating in interactions:
            self.user_item_matrix[user_id, item_id] = rating
        
        # Compute item similarities
        self._compute_item_similarities()
        
        logger.info(f"Item-kNN model trained: {self.n_users} users, {self.n_items} items")
        
        return self
    
    def _compute_item_similarities(self) -> None:
        """Compute item-item similarity matrix."""
        if self.similarity == "cosine":
            self.item_similarities = cosine_similarity(self.user_item_matrix.T)
        elif self.similarity == "pearson":
            # Pearson correlation
            self.item_similarities = np.corrcoef(self.user_item_matrix.T)
            # Handle NaN values
            self.item_similarities = np.nan_to_num(self.item_similarities, nan=0.0)
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity}")
        
        # Set diagonal to 0 (self-similarity)
        np.fill_diagonal(self.item_similarities, 0.0)
    
    def recommend(
        self,
        user_id: int,
        candidate_items: Optional[List[int]] = None,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Recommend items for a user.
        
        Args:
            user_id: User ID.
            candidate_items: Optional list of candidate items.
            top_k: Number of recommendations.
            
        Returns:
            List of (item_id, score) tuples.
        """
        if candidate_items is None:
            candidate_items = list(range(self.n_items))
        
        # Get user's ratings
        user_ratings = self.user_item_matrix[user_id]
        
        # Compute predictions for candidate items
        predictions = []
        for item_id in candidate_items:
            if user_ratings[item_id] == 0:  # Only predict for unrated items
                score = self._predict_user_item(user_id, item_id)
                predictions.append((item_id, score))
        
        # Sort by score and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
    
    def _predict_user_item(self, user_id: int, item_id: int) -> float:
        """Predict rating for user-item pair using similar items.
        
        Args:
            user_id: User ID.
            item_id: Item ID.
            
        Returns:
            Predicted rating.
        """
        user_ratings = self.user_item_matrix[user_id]
        
        # Get similar items
        item_similarities = self.item_similarities[item_id]
        similar_items = np.argsort(item_similarities)[::-1][:self.k]
        
        numerator = 0.0
        denominator = 0.0
        
        for similar_item in similar_items:
            similarity = item_similarities[similar_item]
            rating = user_ratings[similar_item]
            
            if rating > 0 and similarity > self.min_similarity:
                numerator += similarity * rating
                denominator += abs(similarity)
        
        if denominator > 0:
            return numerator / denominator
        else:
            return 0.0
    
    def predict(self, X: Union[List[Tuple[int, int]], np.ndarray]) -> np.ndarray:
        """Predict ratings for user-item pairs.
        
        Args:
            X: List of (user_id, item_id) tuples.
            
        Returns:
            Array of predicted ratings.
        """
        predictions = []
        
        for user_id, item_id in X:
            score = self._predict_user_item(user_id, item_id)
            predictions.append(score)
        
        return np.array(predictions)
    
    def get_similar_items(
        self,
        item_id: int,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Get items similar to a given item.
        
        Args:
            item_id: Item ID.
            top_k: Number of similar items.
            
        Returns:
            List of (item_id, similarity) tuples.
        """
        item_similarities = self.item_similarities[item_id]
        similar_items = np.argsort(item_similarities)[::-1][:top_k]
        
        similarities = [
            (similar_item, item_similarities[similar_item])
            for similar_item in similar_items
        ]
        
        return similarities
