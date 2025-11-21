"""Utility functions for the recommendation system project."""

import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary.
        config_path: Path to save configuration file.
    """
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def ensure_dir(path: Union[str, Path]) -> None:
    """Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def get_project_root() -> Path:
    """Get project root directory.
    
    Returns:
        Path to project root.
    """
    return Path(__file__).parent.parent.parent


def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    """Format metrics dictionary for display.
    
    Args:
        metrics: Dictionary of metric names and values.
        precision: Number of decimal places.
        
    Returns:
        Formatted string.
    """
    lines = []
    for metric, value in metrics.items():
        lines.append(f"{metric}: {value:.{precision}f}")
    return "\n".join(lines)


def create_interaction_matrix(
    interactions: List[Tuple[int, int, float]],
    n_users: int,
    n_items: int
) -> np.ndarray:
    """Create user-item interaction matrix.
    
    Args:
        interactions: List of (user_id, item_id, rating) tuples.
        n_users: Number of users.
        n_items: Number of items.
        
    Returns:
        Interaction matrix of shape (n_users, n_items).
    """
    matrix = np.zeros((n_users, n_items))
    for user_id, item_id, rating in interactions:
        matrix[user_id, item_id] = rating
    return matrix


def get_popular_items(
    interactions: List[Tuple[int, int, float]],
    n_items: int,
    top_k: int = 100
) -> List[int]:
    """Get most popular items based on interaction count.
    
    Args:
        interactions: List of (user_id, item_id, rating) tuples.
        n_items: Number of items.
        top_k: Number of top items to return.
        
    Returns:
        List of most popular item IDs.
    """
    item_counts = np.zeros(n_items)
    for _, item_id, _ in interactions:
        item_counts[item_id] += 1
    
    popular_items = np.argsort(item_counts)[::-1][:top_k]
    return popular_items.tolist()


def calculate_sparsity(interactions: List[Tuple[int, int, float]], n_users: int, n_items: int) -> float:
    """Calculate sparsity of interaction matrix.
    
    Args:
        interactions: List of (user_id, item_id, rating) tuples.
        n_users: Number of users.
        n_items: Number of items.
        
    Returns:
        Sparsity ratio (0 = dense, 1 = sparse).
    """
    total_possible = n_users * n_items
    actual_interactions = len(interactions)
    return 1.0 - (actual_interactions / total_possible)


def split_interactions_by_time(
    interactions: List[Tuple[int, int, float, float]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
    """Split interactions chronologically.
    
    Args:
        interactions: List of (user_id, item_id, rating, timestamp) tuples.
        train_ratio: Ratio of interactions for training.
        val_ratio: Ratio of interactions for validation.
        
    Returns:
        Tuple of (train, val, test) interaction lists.
    """
    # Sort by timestamp
    sorted_interactions = sorted(interactions, key=lambda x: x[3])
    
    n_total = len(sorted_interactions)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_interactions = [(u, i, r) for u, i, r, _ in sorted_interactions[:n_train]]
    val_interactions = [(u, i, r) for u, i, r, _ in sorted_interactions[n_train:n_train + n_val]]
    test_interactions = [(u, i, r) for u, i, r, _ in sorted_interactions[n_train + n_val:]]
    
    return train_interactions, val_interactions, test_interactions


def sample_negative_interactions(
    positive_interactions: List[Tuple[int, int, float]],
    n_users: int,
    n_items: int,
    ratio: float = 1.0
) -> List[Tuple[int, int, float]]:
    """Sample negative interactions for training.
    
    Args:
        positive_interactions: List of positive interactions.
        n_users: Number of users.
        n_items: Number of items.
        ratio: Ratio of negative to positive samples.
        
    Returns:
        List of negative interactions with rating 0.
    """
    # Create set of positive interactions for fast lookup
    positive_set = set((u, i) for u, i, _ in positive_interactions)
    
    n_negative = int(len(positive_interactions) * ratio)
    negative_interactions = []
    
    while len(negative_interactions) < n_negative:
        user_id = np.random.randint(0, n_users)
        item_id = np.random.randint(0, n_items)
        
        if (user_id, item_id) not in positive_set:
            negative_interactions.append((user_id, item_id, 0.0))
    
    return negative_interactions
