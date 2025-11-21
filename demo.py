#!/usr/bin/env python3
"""Quick demonstration of the Factorization Machines recommendation system."""

import logging
from pathlib import Path

from src.data import generate_synthetic_dataset
from src.models.factorization_machine import FactorizationMachine
from src.models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import evaluate_model
from src.utils import set_seed

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Quick demo of the recommendation system."""
    print("🎬 Factorization Machines Recommendation System Demo")
    print("=" * 60)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Generate synthetic dataset
    print("\n📊 Generating synthetic dataset...")
    dataset = generate_synthetic_dataset(
        n_users=100,
        n_items=50,
        n_interactions=500,
        seed=42
    )
    
    print(f"Dataset created: {dataset.n_users} users, {dataset.n_items} items, "
          f"{len(dataset.interactions)} interactions")
    print(f"Sparsity: {dataset.get_sparsity():.3f}")
    
    # Split data
    interactions = dataset.interactions
    train_size = int(0.7 * len(interactions))
    val_size = int(0.15 * len(interactions))
    
    train_interactions = interactions[:train_size]
    val_interactions = interactions[train_size:train_size + val_size]
    test_interactions = interactions[train_size + val_size:]
    
    print(f"\nData split: {len(train_interactions)} train, {len(val_interactions)} val, "
          f"{len(test_interactions)} test")
    
    # Train Factorization Machine
    print("\n🤖 Training Factorization Machine...")
    n_users = max(u for u, _, _ in train_interactions) + 1
    n_items = max(i for _, i, _ in train_interactions) + 1
    n_features = n_users + n_items
    
    fm_model = FactorizationMachine(
        n_features=n_features,
        latent_dim=32,
        learning_rate=0.01,
        reg_param=0.01,
        epochs=50,
        random_state=42
    )
    
    # Prepare training data
    X_train = [(user_id, item_id) for user_id, item_id, _ in train_interactions]
    y_train = [rating for _, _, rating in train_interactions]
    
    X_val = [(user_id, item_id) for user_id, item_id, _ in val_interactions]
    y_val = [rating for _, _, rating in val_interactions]
    
    # Train model
    fm_model.fit(X_train, y_train, X_val, y_val)
    
    # Train baseline models
    print("\n📈 Training baseline models...")
    
    popularity_model = PopularityRecommender().fit(train_interactions)
    user_knn_model = UserKNNRecommender(k=10).fit(train_interactions)
    item_knn_model = ItemKNNRecommender(k=10).fit(train_interactions)
    
    # Evaluate models
    print("\n📊 Evaluating models...")
    
    models = {
        'Factorization Machine': fm_model,
        'Popularity': popularity_model,
        'User-kNN': user_knn_model,
        'Item-kNN': item_knn_model
    }
    
    results = {}
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        
        try:
            metrics = evaluate_model(
                model=model,
                test_interactions=test_interactions,
                train_interactions=train_interactions,
                items=dataset.items,
                k_values=[5, 10]
            )
            results[model_name] = metrics
            
            # Print key metrics
            print(f"  NDCG@10: {metrics.get('ndcg@10', 0):.4f}")
            print(f"  Precision@10: {metrics.get('precision@10', 0):.4f}")
            print(f"  Recall@10: {metrics.get('recall@10', 0):.4f}")
            
        except Exception as e:
            print(f"  Error: {e}")
            results[model_name] = {}
    
    # Show recommendations for a user
    print("\n🎯 Sample Recommendations for User 0:")
    user_id = 0
    
    for model_name, model in models.items():
        if hasattr(model, 'recommend'):
            try:
                recommendations = model.recommend(user_id, top_k=5)
                print(f"\n{model_name}:")
                for i, (item_id, score) in enumerate(recommendations, 1):
                    item_title = dataset.items.get(item_id, {}).get('title', f'Item {item_id}')
                    print(f"  {i}. {item_title} (ID: {item_id}, Score: {score:.3f})")
            except Exception as e:
                print(f"{model_name}: Error - {e}")
    
    # Show similar items
    print("\n🔍 Similar Items to Item 0:")
    item_id = 0
    
    for model_name, model in models.items():
        if hasattr(model, 'get_similar_items'):
            try:
                similar_items = model.get_similar_items(item_id, top_k=3)
                print(f"\n{model_name}:")
                for i, (similar_item_id, similarity) in enumerate(similar_items, 1):
                    item_title = dataset.items.get(similar_item_id, {}).get('title', f'Item {similar_item_id}')
                    print(f"  {i}. {item_title} (ID: {similar_item_id}, Similarity: {similarity:.3f})")
            except Exception as e:
                print(f"{model_name}: Error - {e}")
    
    # Model comparison
    print("\n🏆 Model Performance Summary:")
    print("-" * 50)
    print(f"{'Model':<20} {'NDCG@10':<10} {'Precision@10':<15} {'Recall@10':<12}")
    print("-" * 50)
    
    for model_name, metrics in results.items():
        ndcg = metrics.get('ndcg@10', 0)
        precision = metrics.get('precision@10', 0)
        recall = metrics.get('recall@10', 0)
        print(f"{model_name:<20} {ndcg:<10.4f} {precision:<15.4f} {recall:<12.4f}")
    
    print("\n✅ Demo completed successfully!")
    print("\nTo run the full pipeline with experiments and visualizations:")
    print("python scripts/run_pipeline.py --generate_data")
    print("\nTo launch the interactive demo:")
    print("streamlit run scripts/demo.py")


if __name__ == '__main__':
    main()
