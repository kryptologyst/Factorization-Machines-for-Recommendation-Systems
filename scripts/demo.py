#!/usr/bin/env python3
"""Interactive Streamlit demo for the recommendation system."""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data import RecommendationDataset
from src.models.factorization_machine import FactorizationMachine
from src.models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.utils import load_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Factorization Machines Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data_and_models(data_dir: str, models_dir: str) -> Tuple[RecommendationDataset, Dict[str, object], Dict]:
    """Load dataset and trained models.
    
    Args:
        data_dir: Data directory path.
        models_dir: Models directory path.
        
    Returns:
        Tuple of (dataset, models, config).
    """
    try:
        # Load dataset
        dataset = RecommendationDataset.load_from_csv(
            interactions_path=Path(data_dir) / 'interactions.csv',
            items_path=Path(data_dir) / 'items.csv',
            users_path=Path(data_dir) / 'users.csv'
        )
        
        # Load models
        models = {}
        models_path = Path(models_dir)
        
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
        
        # Load config
        config_path = models_path / 'config.yaml'
        config = load_config(config_path) if config_path.exists() else {}
        
        return dataset, models, config
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, {}, {}


def display_user_recommendations(dataset: RecommendationDataset, models: Dict[str, object], user_id: int):
    """Display recommendations for a specific user.
    
    Args:
        dataset: Dataset object.
        models: Dictionary of trained models.
        user_id: User ID.
    """
    st.subheader(f"Recommendations for User {user_id}")
    
    # Get user's interaction history
    user_interactions = dataset.get_user_interactions(user_id)
    
    if user_interactions:
        st.write("**User's Interaction History:**")
        interaction_df = pd.DataFrame(user_interactions, columns=['Item ID', 'Rating'])
        
        # Add item metadata if available
        if dataset.items:
            interaction_df['Title'] = interaction_df['Item ID'].map(
                lambda x: dataset.items.get(x, {}).get('title', f'Item {x}')
            )
            interaction_df['Category'] = interaction_df['Item ID'].map(
                lambda x: dataset.items.get(x, {}).get('category', 'Unknown')
            )
        
        st.dataframe(interaction_df, use_container_width=True)
    
    # Get recommendations from each model
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Recommendations:**")
        
        for model_name, model in models.items():
            if hasattr(model, 'recommend'):
                try:
                    recommendations = model.recommend(user_id, top_k=10)
                    
                    if recommendations:
                        rec_df = pd.DataFrame(recommendations, columns=['Item ID', 'Score'])
                        
                        # Add item metadata
                        if dataset.items:
                            rec_df['Title'] = rec_df['Item ID'].map(
                                lambda x: dataset.items.get(x, {}).get('title', f'Item {x}')
                            )
                            rec_df['Category'] = rec_df['Item ID'].map(
                                lambda x: dataset.items.get(x, {}).get('category', 'Unknown')
                            )
                        
                        st.write(f"**{model_name.replace('_', ' ').title()}:**")
                        st.dataframe(rec_df, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"Error getting recommendations from {model_name}: {e}")
    
    with col2:
        st.write("**Recommendation Analysis:**")
        
        # Create visualization of recommendation scores
        if 'factorization_machine' in models:
            try:
                fm_model = models['factorization_machine']
                recommendations = fm_model.recommend(user_id, top_k=10)
                
                if recommendations:
                    items, scores = zip(*recommendations)
                    
                    fig = px.bar(
                        x=list(range(len(items))),
                        y=scores,
                        title="Recommendation Scores",
                        labels={'x': 'Rank', 'y': 'Score'}
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error creating visualization: {e}")


def display_item_similarity(dataset: RecommendationDataset, models: Dict[str, object], item_id: int):
    """Display similar items for a specific item.
    
    Args:
        dataset: Dataset object.
        models: Dictionary of trained models.
        item_id: Item ID.
    """
    st.subheader(f"Similar Items to Item {item_id}")
    
    # Display item information
    if dataset.items and item_id in dataset.items:
        item_info = dataset.items[item_id]
        st.write("**Item Information:**")
        for key, value in item_info.items():
            st.write(f"**{key.title()}:** {value}")
    
    # Get similar items from models that support it
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Similar Items:**")
        
        for model_name, model in models.items():
            if hasattr(model, 'get_similar_items'):
                try:
                    similar_items = model.get_similar_items(item_id, top_k=10)
                    
                    if similar_items:
                        sim_df = pd.DataFrame(similar_items, columns=['Item ID', 'Similarity'])
                        
                        # Add item metadata
                        if dataset.items:
                            sim_df['Title'] = sim_df['Item ID'].map(
                                lambda x: dataset.items.get(x, {}).get('title', f'Item {x}')
                            )
                            sim_df['Category'] = sim_df['Item ID'].map(
                                lambda x: dataset.items.get(x, {}).get('category', 'Unknown')
                            )
                        
                        st.write(f"**{model_name.replace('_', ' ').title()}:**")
                        st.dataframe(sim_df, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"Error getting similar items from {model_name}: {e}")
    
    with col2:
        st.write("**Similarity Analysis:**")
        
        # Create visualization of similarity scores
        if 'item_knn' in models:
            try:
                item_knn_model = models['item_knn']
                similar_items = item_knn_model.get_similar_items(item_id, top_k=10)
                
                if similar_items:
                    items, similarities = zip(*similar_items)
                    
                    fig = px.bar(
                        x=list(range(len(items))),
                        y=similarities,
                        title="Item Similarity Scores",
                        labels={'x': 'Rank', 'y': 'Similarity'}
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error creating similarity visualization: {e}")


def display_model_comparison(models: Dict[str, object], dataset: RecommendationDataset):
    """Display model comparison metrics.
    
    Args:
        models: Dictionary of trained models.
        dataset: Dataset object.
    """
    st.subheader("Model Performance Comparison")
    
    # Load evaluation results if available
    models_dir = Path('models')
    results_path = models_dir / 'evaluation_results.csv'
    
    if results_path.exists():
        results_df = pd.read_csv(results_path, index_col=0)
        
        # Display key metrics
        key_metrics = ['ndcg@10', 'precision@10', 'recall@10', 'map@10', 'hitrate@10']
        available_metrics = [m for m in key_metrics if m in results_df.columns]
        
        if available_metrics:
            st.write("**Key Performance Metrics:**")
            
            # Create subplots for different metrics
            fig = make_subplots(
                rows=len(available_metrics),
                cols=1,
                subplot_titles=[m.replace('@', ' @') for m in available_metrics],
                vertical_spacing=0.1
            )
            
            for i, metric in enumerate(available_metrics):
                fig.add_trace(
                    go.Bar(
                        x=results_df.index,
                        y=results_df[metric],
                        name=metric,
                        showlegend=False
                    ),
                    row=i+1,
                    col=1
                )
            
            fig.update_layout(
                height=200 * len(available_metrics),
                title_text="Model Performance Comparison",
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display detailed results table
            st.write("**Detailed Results:**")
            st.dataframe(results_df, use_container_width=True)
        else:
            st.warning("No evaluation results found.")
    else:
        st.warning("Evaluation results not found. Please run training first.")


def display_dataset_statistics(dataset: RecommendationDataset):
    """Display dataset statistics.
    
    Args:
        dataset: Dataset object.
    """
    st.subheader("Dataset Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", dataset.n_users)
    
    with col2:
        st.metric("Total Items", dataset.n_items)
    
    with col3:
        st.metric("Total Interactions", len(dataset.interactions))
    
    with col4:
        st.metric("Sparsity", f"{dataset.get_sparsity():.3f}")
    
    # Interaction distribution
    st.write("**Interaction Distribution:**")
    
    # User interaction counts
    user_counts = {}
    item_counts = {}
    
    for user_id, item_id, rating in dataset.interactions:
        user_counts[user_id] = user_counts.get(user_id, 0) + 1
        item_counts[item_id] = item_counts.get(item_id, 0) + 1
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Interactions per User:**")
        user_count_df = pd.DataFrame(list(user_counts.values()), columns=['Count'])
        fig = px.histogram(user_count_df, x='Count', title='User Interaction Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("**Interactions per Item:**")
        item_count_df = pd.DataFrame(list(item_counts.values()), columns=['Count'])
        fig = px.histogram(item_count_df, x='Count', title='Item Interaction Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    # Rating distribution
    if dataset.interactions:
        st.write("**Rating Distribution:**")
        ratings = [rating for _, _, rating in dataset.interactions]
        rating_df = pd.DataFrame(ratings, columns=['Rating'])
        fig = px.histogram(rating_df, x='Rating', title='Rating Distribution')
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main Streamlit application."""
    st.markdown('<h1 class="main-header">🎬 Factorization Machines Recommendation System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["User Recommendations", "Item Similarity", "Model Comparison", "Dataset Statistics"]
    )
    
    # Load data and models
    with st.spinner("Loading data and models..."):
        dataset, models, config = load_data_and_models('data/processed', 'models')
    
    if dataset is None:
        st.error("Failed to load dataset. Please ensure data files exist in data/processed/")
        return
    
    if not models:
        st.warning("No trained models found. Please run training first.")
        return
    
    # Display available models
    st.sidebar.write("**Available Models:**")
    for model_name in models.keys():
        st.sidebar.write(f"✓ {model_name.replace('_', ' ').title()}")
    
    # Main content based on selected page
    if page == "User Recommendations":
        st.header("User Recommendations")
        
        # User selection
        user_id = st.selectbox(
            "Select User ID",
            range(dataset.n_users),
            format_func=lambda x: f"User {x}"
        )
        
        display_user_recommendations(dataset, models, user_id)
        
    elif page == "Item Similarity":
        st.header("Item Similarity")
        
        # Item selection
        item_id = st.selectbox(
            "Select Item ID",
            range(dataset.n_items),
            format_func=lambda x: f"Item {x}"
        )
        
        display_item_similarity(dataset, models, item_id)
        
    elif page == "Model Comparison":
        display_model_comparison(models, dataset)
        
    elif page == "Dataset Statistics":
        display_dataset_statistics(dataset)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Factorization Machines Recommendation System** | "
        "Built with Streamlit and modern ML practices"
    )


if __name__ == '__main__':
    main()
