"""Data loading and preprocessing utilities for recommendation systems."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from ..utils import ensure_dir, get_project_root

logger = logging.getLogger(__name__)


class RecommendationDataset:
    """Dataset class for recommendation system data."""
    
    def __init__(
        self,
        interactions: List[Tuple[int, int, float]],
        items: Optional[Dict[int, Dict]] = None,
        users: Optional[Dict[int, Dict]] = None,
        n_users: Optional[int] = None,
        n_items: Optional[int] = None
    ):
        """Initialize dataset.
        
        Args:
            interactions: List of (user_id, item_id, rating) tuples.
            items: Optional item metadata dictionary.
            users: Optional user metadata dictionary.
            n_users: Number of users (inferred if not provided).
            n_items: Number of items (inferred if not provided).
        """
        self.interactions = interactions
        self.items = items or {}
        self.users = users or {}
        
        # Infer dimensions if not provided
        if n_users is None:
            self.n_users = max(u for u, _, _ in interactions) + 1
        else:
            self.n_users = n_users
            
        if n_items is None:
            self.n_items = max(i for _, i, _ in interactions) + 1
        else:
            self.n_items = n_items
        
        # Calculate total number of features
        self.n_features = self._calculate_n_features()
        
        logger.info(f"Dataset loaded: {self.n_users} users, {self.n_items} items, "
                   f"{len(interactions)} interactions, {self.n_features} features")
    
    def _calculate_n_features(self) -> int:
        """Calculate total number of features."""
        # User features: one-hot encoding
        user_features = self.n_users
        
        # Item features: one-hot encoding
        item_features = self.n_items
        
        # Additional categorical features from metadata
        categorical_features = 0
        if self.items:
            # Add features for each categorical attribute in items
            for item_data in self.items.values():
                for key, value in item_data.items():
                    if isinstance(value, str):
                        categorical_features += 1
        
        if self.users:
            # Add features for each categorical attribute in users
            for user_data in self.users.values():
                for key, value in user_data.items():
                    if isinstance(value, str):
                        categorical_features += 1
        
        return user_features + item_features + categorical_features
    
    @classmethod
    def load_from_csv(
        cls,
        interactions_path: Union[str, Path],
        items_path: Optional[Union[str, Path]] = None,
        users_path: Optional[Union[str, Path]] = None
    ) -> "RecommendationDataset":
        """Load dataset from CSV files.
        
        Args:
            interactions_path: Path to interactions CSV file.
            items_path: Optional path to items CSV file.
            users_path: Optional path to users CSV file.
            
        Returns:
            RecommendationDataset instance.
        """
        # Load interactions
        interactions_df = pd.read_csv(interactions_path)
        interactions = [
            (row['user_id'], row['item_id'], row['rating'])
            for _, row in interactions_df.iterrows()
        ]
        
        # Load items metadata
        items = None
        if items_path and Path(items_path).exists():
            items_df = pd.read_csv(items_path)
            items = {
                row['item_id']: row.to_dict()
                for _, row in items_df.iterrows()
            }
        
        # Load users metadata
        users = None
        if users_path and Path(users_path).exists():
            users_df = pd.read_csv(users_path)
            users = {
                row['user_id']: row.to_dict()
                for _, row in users_df.iterrows()
            }
        
        return cls(interactions, items, users)
    
    def save_to_csv(
        self,
        interactions_path: Union[str, Path],
        items_path: Optional[Union[str, Path]] = None,
        users_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Save dataset to CSV files.
        
        Args:
            interactions_path: Path to save interactions CSV file.
            items_path: Optional path to save items CSV file.
            users_path: Optional path to save users CSV file.
        """
        # Save interactions
        interactions_df = pd.DataFrame(
            self.interactions,
            columns=['user_id', 'item_id', 'rating']
        )
        interactions_df.to_csv(interactions_path, index=False)
        
        # Save items metadata
        if items_path and self.items:
            items_data = []
            for item_id, item_data in self.items.items():
                row = {'item_id': item_id}
                row.update(item_data)
                items_data.append(row)
            
            items_df = pd.DataFrame(items_data)
            items_df.to_csv(items_path, index=False)
        
        # Save users metadata
        if users_path and self.users:
            users_data = []
            for user_id, user_data in self.users.items():
                row = {'user_id': user_id}
                row.update(user_data)
                users_data.append(row)
            
            users_df = pd.DataFrame(users_data)
            users_df.to_csv(users_path, index=False)
    
    def get_user_interactions(self, user_id: int) -> List[Tuple[int, float]]:
        """Get all interactions for a specific user.
        
        Args:
            user_id: User ID.
            
        Returns:
            List of (item_id, rating) tuples.
        """
        return [(item_id, rating) for u, item_id, rating in self.interactions if u == user_id]
    
    def get_item_interactions(self, item_id: int) -> List[Tuple[int, float]]:
        """Get all interactions for a specific item.
        
        Args:
            item_id: Item ID.
            
        Returns:
            List of (user_id, rating) tuples.
        """
        return [(user_id, rating) for user_id, i, rating in self.interactions if i == item_id]
    
    def get_interaction_matrix(self) -> np.ndarray:
        """Get user-item interaction matrix.
        
        Returns:
            Interaction matrix of shape (n_users, n_items).
        """
        matrix = np.zeros((self.n_users, self.n_items))
        for user_id, item_id, rating in self.interactions:
            matrix[user_id, item_id] = rating
        return matrix
    
    def get_sparsity(self) -> float:
        """Calculate sparsity of the interaction matrix.
        
        Returns:
            Sparsity ratio (0 = dense, 1 = sparse).
        """
        total_possible = self.n_users * self.n_items
        actual_interactions = len(self.interactions)
        return 1.0 - (actual_interactions / total_possible)
    
    def filter_by_min_interactions(self, min_interactions: int = 5) -> "RecommendationDataset":
        """Filter dataset to keep only users/items with minimum interactions.
        
        Args:
            min_interactions: Minimum number of interactions required.
            
        Returns:
            Filtered RecommendationDataset.
        """
        # Count interactions per user and item
        user_counts = {}
        item_counts = {}
        
        for user_id, item_id, rating in self.interactions:
            user_counts[user_id] = user_counts.get(user_id, 0) + 1
            item_counts[item_id] = item_counts.get(item_id, 0) + 1
        
        # Filter interactions
        filtered_interactions = []
        for user_id, item_id, rating in self.interactions:
            if (user_counts[user_id] >= min_interactions and 
                item_counts[item_id] >= min_interactions):
                filtered_interactions.append((user_id, item_id, rating))
        
        logger.info(f"Filtered dataset: {len(filtered_interactions)} interactions "
                   f"(from {len(self.interactions)})")
        
        return RecommendationDataset(
            filtered_interactions,
            self.items,
            self.users
        )


def generate_synthetic_dataset(
    n_users: int = 1000,
    n_items: int = 500,
    n_interactions: int = 10000,
    rating_range: Tuple[float, float] = (1.0, 5.0),
    sparsity: float = 0.95,
    seed: int = 42
) -> RecommendationDataset:
    """Generate synthetic recommendation dataset.
    
    Args:
        n_users: Number of users.
        n_items: Number of items.
        n_interactions: Number of interactions to generate.
        rating_range: Range of rating values.
        sparsity: Target sparsity level.
        seed: Random seed.
        
    Returns:
        Generated RecommendationDataset.
    """
    np.random.seed(seed)
    
    # Generate interactions
    interactions = []
    interaction_set = set()
    
    while len(interactions) < n_interactions:
        user_id = np.random.randint(0, n_users)
        item_id = np.random.randint(0, n_items)
        
        if (user_id, item_id) not in interaction_set:
            rating = np.random.uniform(rating_range[0], rating_range[1])
            interactions.append((user_id, item_id, rating))
            interaction_set.add((user_id, item_id))
    
    # Generate item metadata
    items = {}
    categories = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller']
    
    for item_id in range(n_items):
        items[item_id] = {
            'title': f'Item {item_id}',
            'category': np.random.choice(categories),
            'year': np.random.randint(1990, 2024),
            'rating': np.random.uniform(1.0, 5.0)
        }
    
    # Generate user metadata
    users = {}
    genders = ['M', 'F']
    locations = ['NYC', 'LA', 'Chicago', 'Houston', 'Phoenix']
    
    for user_id in range(n_users):
        users[user_id] = {
            'age': np.random.randint(18, 65),
            'gender': np.random.choice(genders),
            'location': np.random.choice(locations)
        }
    
    return RecommendationDataset(interactions, items, users, n_users, n_items)
