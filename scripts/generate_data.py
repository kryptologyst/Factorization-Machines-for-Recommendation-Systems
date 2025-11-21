#!/usr/bin/env python3
"""Data generation script for creating synthetic recommendation datasets."""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.data import RecommendationDataset, generate_synthetic_dataset
from src.utils import set_seed, ensure_dir

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_movielens_like_dataset(
    n_users: int = 1000,
    n_items: int = 500,
    n_interactions: int = 10000,
    rating_range: Tuple[float, float] = (1.0, 5.0),
    seed: int = 42
) -> RecommendationDataset:
    """Generate a MovieLens-like synthetic dataset.
    
    Args:
        n_users: Number of users.
        n_items: Number of items.
        n_interactions: Number of interactions to generate.
        rating_range: Range of rating values.
        seed: Random seed.
        
    Returns:
        Generated RecommendationDataset.
    """
    set_seed(seed)
    
    # Generate interactions with realistic patterns
    interactions = []
    interaction_set = set()
    
    # Create user and item popularity distributions
    user_popularity = np.random.exponential(1.0, n_users)
    user_popularity = user_popularity / user_popularity.sum()
    
    item_popularity = np.random.exponential(1.0, n_items)
    item_popularity = item_popularity / item_popularity.sum()
    
    # Generate interactions
    while len(interactions) < n_interactions:
        # Sample user and item based on popularity
        user_id = np.random.choice(n_users, p=user_popularity)
        item_id = np.random.choice(n_items, p=item_popularity)
        
        if (user_id, item_id) not in interaction_set:
            # Generate rating with some bias towards higher ratings
            base_rating = np.random.uniform(rating_range[0], rating_range[1])
            
            # Add some user-specific bias
            user_bias = np.random.normal(0, 0.5)
            rating = np.clip(base_rating + user_bias, rating_range[0], rating_range[1])
            
            interactions.append((user_id, item_id, rating))
            interaction_set.add((user_id, item_id))
    
    # Generate item metadata
    items = {}
    categories = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller', 'Documentary']
    genres = ['Adventure', 'Animation', 'Biography', 'Crime', 'Family', 'Fantasy', 'History', 'Music']
    
    for item_id in range(n_items):
        # Generate multiple categories and genres
        item_categories = np.random.choice(categories, size=np.random.randint(1, 4), replace=False)
        item_genres = np.random.choice(genres, size=np.random.randint(1, 3), replace=False)
        
        items[item_id] = {
            'title': f'Movie {item_id}',
            'category': ','.join(item_categories),
            'genres': ','.join(item_genres),
            'year': np.random.randint(1990, 2024),
            'rating': np.random.uniform(1.0, 5.0),
            'runtime': np.random.randint(60, 180),
            'budget': np.random.randint(1000000, 200000000)
        }
    
    # Generate user metadata
    users = {}
    genders = ['M', 'F', 'Other']
    locations = ['NYC', 'LA', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio', 'San Diego']
    occupations = ['Student', 'Engineer', 'Teacher', 'Doctor', 'Artist', 'Manager', 'Retired', 'Other']
    
    for user_id in range(n_users):
        users[user_id] = {
            'age': np.random.randint(18, 65),
            'gender': np.random.choice(genders),
            'location': np.random.choice(locations),
            'occupation': np.random.choice(occupations),
            'join_date': f"2020-{np.random.randint(1, 13):02d}-{np.random.randint(1, 29):02d}"
        }
    
    return RecommendationDataset(interactions, items, users, n_users, n_items)


def main():
    """Main function for data generation."""
    parser = argparse.ArgumentParser(description='Generate synthetic recommendation datasets')
    parser.add_argument('--n_users', type=int, default=1000, help='Number of users')
    parser.add_argument('--n_items', type=int, default=500, help='Number of items')
    parser.add_argument('--n_interactions', type=int, default=10000, help='Number of interactions')
    parser.add_argument('--output_dir', type=str, default='data/processed', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--dataset_type', type=str, default='movielens', 
                       choices=['movielens', 'simple'], help='Dataset type')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    
    logger.info(f"Generating {args.dataset_type} dataset with {args.n_users} users, "
                f"{args.n_items} items, {args.n_interactions} interactions")
    
    # Generate dataset
    if args.dataset_type == 'movielens':
        dataset = generate_movielens_like_dataset(
            n_users=args.n_users,
            n_items=args.n_items,
            n_interactions=args.n_interactions,
            seed=args.seed
        )
    else:
        dataset = generate_synthetic_dataset(
            n_users=args.n_users,
            n_items=args.n_items,
            n_interactions=args.n_interactions,
            seed=args.seed
        )
    
    # Save dataset
    interactions_path = output_dir / 'interactions.csv'
    items_path = output_dir / 'items.csv'
    users_path = output_dir / 'users.csv'
    
    dataset.save_to_csv(interactions_path, items_path, users_path)
    
    logger.info(f"Dataset saved to {output_dir}")
    logger.info(f"Sparsity: {dataset.get_sparsity():.4f}")
    logger.info(f"Average interactions per user: {len(dataset.interactions) / dataset.n_users:.2f}")
    logger.info(f"Average interactions per item: {len(dataset.interactions) / dataset.n_items:.2f}")


if __name__ == '__main__':
    main()
