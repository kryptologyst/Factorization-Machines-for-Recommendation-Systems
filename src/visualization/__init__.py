"""Visualization utilities for recommendation system analysis."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

from src.data import RecommendationDataset
from src.models.factorization_machine import FactorizationMachine

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class RecommendationVisualizer:
    """Comprehensive visualization utilities for recommendation systems."""
    
    def __init__(self, output_dir: str = "assets/plots"):
        """Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Visualizer initialized with output directory: {self.output_dir}")
    
    def plot_model_comparison(
        self,
        results_df: pd.DataFrame,
        metrics: List[str] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot model comparison across multiple metrics.
        
        Args:
            results_df: DataFrame with model results.
            metrics: List of metrics to plot.
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        if metrics is None:
            metrics = ['ndcg@10', 'precision@10', 'recall@10', 'map@10', 'hitrate@10']
        
        # Filter available metrics
        available_metrics = [m for m in metrics if m in results_df.columns]
        
        if not available_metrics:
            logger.warning("No metrics available for plotting")
            return go.Figure()
        
        # Create subplots
        fig = make_subplots(
            rows=len(available_metrics),
            cols=1,
            subplot_titles=[m.replace('@', ' @') for m in available_metrics],
            vertical_spacing=0.1
        )
        
        # Get unique models
        models = results_df['model'].unique()
        colors = px.colors.qualitative.Set1[:len(models)]
        
        for i, metric in enumerate(available_metrics):
            for j, model in enumerate(models):
                model_data = results_df[results_df['model'] == model]
                
                fig.add_trace(
                    go.Bar(
                        x=[model],
                        y=[model_data[metric].max()],
                        name=model,
                        marker_color=colors[j],
                        showlegend=(i == 0)  # Only show legend for first subplot
                    ),
                    row=i+1,
                    col=1
                )
        
        fig.update_layout(
            height=200 * len(available_metrics),
            title_text="Model Performance Comparison",
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Model comparison plot saved to {save_path}")
        
        return fig
    
    def plot_ablation_study(
        self,
        ablation_df: pd.DataFrame,
        model_name: str,
        metric: str = 'ndcg@10',
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot ablation study results.
        
        Args:
            ablation_df: DataFrame with ablation results.
            model_name: Name of the model.
            metric: Metric to plot.
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        if metric not in ablation_df.columns:
            logger.warning(f"Metric {metric} not found in ablation data")
            return go.Figure()
        
        # Get parameter columns (exclude model and metrics)
        metric_cols = [col for col in ablation_df.columns if '@' in col]
        param_cols = [col for col in ablation_df.columns if col not in ['model'] + metric_cols]
        
        if not param_cols:
            logger.warning("No parameter columns found for ablation study")
            return go.Figure()
        
        # Create parallel coordinates plot
        fig = go.Figure(data=
            go.Parcoords(
                line=dict(color=ablation_df[metric],
                         colorscale='Viridis',
                         showscale=True,
                         colorbar=dict(title=metric)),
                dimensions=list([
                    dict(label=col, values=ablation_df[col])
                    for col in param_cols
                ])
            )
        )
        
        fig.update_layout(
            title=f"{model_name.title()} Ablation Study - {metric}",
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Ablation study plot saved to {save_path}")
        
        return fig
    
    def plot_dataset_statistics(
        self,
        dataset: RecommendationDataset,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot dataset statistics.
        
        Args:
            dataset: Dataset object.
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        # Calculate statistics
        user_counts = {}
        item_counts = {}
        ratings = []
        
        for user_id, item_id, rating in dataset.interactions:
            user_counts[user_id] = user_counts.get(user_id, 0) + 1
            item_counts[item_id] = item_counts.get(item_id, 0) + 1
            ratings.append(rating)
        
        # Create subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                'User Interaction Distribution',
                'Item Interaction Distribution',
                'Rating Distribution',
                'Interaction Matrix Sparsity'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # User interaction distribution
        user_count_values = list(user_counts.values())
        fig.add_trace(
            go.Histogram(x=user_count_values, name='Users', nbinsx=20),
            row=1, col=1
        )
        
        # Item interaction distribution
        item_count_values = list(item_counts.values())
        fig.add_trace(
            go.Histogram(x=item_count_values, name='Items', nbinsx=20),
            row=1, col=2
        )
        
        # Rating distribution
        fig.add_trace(
            go.Histogram(x=ratings, name='Ratings', nbinsx=20),
            row=2, col=1
        )
        
        # Sparsity visualization
        sparsity = dataset.get_sparsity()
        fig.add_trace(
            go.Bar(x=['Sparsity'], y=[sparsity], name='Sparsity'),
            row=2, col=2
        )
        
        fig.update_layout(
            height=600,
            title_text="Dataset Statistics",
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Dataset statistics plot saved to {save_path}")
        
        return fig
    
    def plot_item_embeddings(
        self,
        model: FactorizationMachine,
        dataset: RecommendationDataset,
        method: str = 'tsne',
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot item embeddings in 2D space.
        
        Args:
            model: Trained Factorization Machine model.
            dataset: Dataset object.
            method: Dimensionality reduction method ('tsne', 'pca', 'umap').
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        # Extract item embeddings
        item_offset = model.n_features // 2
        item_embeddings = model.V[item_offset:item_offset + dataset.n_items]
        
        # Apply dimensionality reduction
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method == 'pca':
            reducer = PCA(n_components=2)
        elif method == 'umap':
            reducer = umap.UMAP(n_components=2, random_state=42)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        embeddings_2d = reducer.fit_transform(item_embeddings)
        
        # Create plot
        fig = go.Figure()
        
        # Add item points
        fig.add_trace(
            go.Scatter(
                x=embeddings_2d[:, 0],
                y=embeddings_2d[:, 1],
                mode='markers',
                marker=dict(
                    size=8,
                    color=list(range(dataset.n_items)),
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title='Item ID')
                ),
                text=[f'Item {i}' for i in range(dataset.n_items)],
                hovertemplate='Item %{text}<br>X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>'
            )
        )
        
        fig.update_layout(
            title=f"Item Embeddings ({method.upper()})",
            xaxis_title=f"{method.upper()} 1",
            yaxis_title=f"{method.upper()} 2",
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Item embeddings plot saved to {save_path}")
        
        return fig
    
    def plot_recommendation_coverage(
        self,
        models: Dict[str, Any],
        dataset: RecommendationDataset,
        k_values: List[int] = [5, 10, 20],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot recommendation coverage vs k.
        
        Args:
            models: Dictionary of trained models.
            dataset: Dataset object.
            k_values: List of k values to test.
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        coverage_data = []
        
        for model_name, model in models.items():
            if not hasattr(model, 'recommend'):
                continue
            
            for k in k_values:
                # Get recommendations for all users
                all_recommended_items = set()
                
                for user_id in range(dataset.n_users):
                    try:
                        recommendations = model.recommend(user_id, top_k=k)
                        recommended_items = [item_id for item_id, _ in recommendations]
                        all_recommended_items.update(recommended_items)
                    except:
                        continue
                
                coverage = len(all_recommended_items) / dataset.n_items
                coverage_data.append({
                    'model': model_name,
                    'k': k,
                    'coverage': coverage
                })
        
        coverage_df = pd.DataFrame(coverage_data)
        
        if coverage_df.empty:
            logger.warning("No coverage data available")
            return go.Figure()
        
        # Create plot
        fig = px.line(
            coverage_df,
            x='k',
            y='coverage',
            color='model',
            title='Recommendation Coverage vs K',
            markers=True
        )
        
        fig.update_layout(
            xaxis_title='K (Number of Recommendations)',
            yaxis_title='Coverage',
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Coverage plot saved to {save_path}")
        
        return fig
    
    def plot_metric_trends(
        self,
        results_df: pd.DataFrame,
        metric: str = 'ndcg@10',
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot metric trends across different configurations.
        
        Args:
            results_df: DataFrame with results.
            metric: Metric to plot.
            save_path: Optional path to save plot.
            
        Returns:
            Plotly figure.
        """
        if metric not in results_df.columns:
            logger.warning(f"Metric {metric} not found in results")
            return go.Figure()
        
        # Get parameter columns
        metric_cols = [col for col in results_df.columns if '@' in col]
        param_cols = [col for col in results_df.columns if col not in ['model'] + metric_cols]
        
        if not param_cols:
            logger.warning("No parameter columns found")
            return go.Figure()
        
        # Create parallel coordinates plot
        fig = go.Figure(data=
            go.Parcoords(
                line=dict(color=results_df[metric],
                         colorscale='Viridis',
                         showscale=True,
                         colorbar=dict(title=metric)),
                dimensions=list([
                    dict(label=col, values=results_df[col])
                    for col in param_cols
                ])
            )
        )
        
        fig.update_layout(
            title=f"Parameter Impact on {metric}",
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Metric trends plot saved to {save_path}")
        
        return fig
    
    def create_comprehensive_report(
        self,
        results_df: pd.DataFrame,
        dataset: RecommendationDataset,
        models: Dict[str, Any],
        output_dir: Optional[str] = None
    ) -> None:
        """Create comprehensive visualization report.
        
        Args:
            results_df: DataFrame with results.
            dataset: Dataset object.
            models: Dictionary of trained models.
            output_dir: Output directory for plots.
        """
        if output_dir:
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Creating comprehensive visualization report...")
        
        # Model comparison
        self.plot_model_comparison(
            results_df,
            save_path=str(self.output_dir / 'model_comparison.html')
        )
        
        # Dataset statistics
        self.plot_dataset_statistics(
            dataset,
            save_path=str(self.output_dir / 'dataset_statistics.html')
        )
        
        # Coverage analysis
        self.plot_recommendation_coverage(
            models,
            dataset,
            save_path=str(self.output_dir / 'coverage_analysis.html')
        )
        
        # Metric trends
        self.plot_metric_trends(
            results_df,
            save_path=str(self.output_dir / 'metric_trends.html')
        )
        
        # Item embeddings (if Factorization Machine is available)
        if 'factorization_machine' in models:
            fm_model = models['factorization_machine']
            if isinstance(fm_model, FactorizationMachine):
                self.plot_item_embeddings(
                    fm_model,
                    dataset,
                    save_path=str(self.output_dir / 'item_embeddings.html')
                )
        
        logger.info(f"Comprehensive report created in {self.output_dir}")


def create_visualization_report(
    results_path: str,
    data_dir: str,
    models_dir: str,
    output_dir: str = "assets/plots"
) -> None:
    """Convenience function to create visualization report.
    
    Args:
        results_path: Path to results CSV file.
        data_dir: Data directory path.
        models_dir: Models directory path.
        output_dir: Output directory for plots.
    """
    # Load data
    results_df = pd.read_csv(results_path)
    
    from src.data import RecommendationDataset
    dataset = RecommendationDataset.load_from_csv(
        interactions_path=Path(data_dir) / 'interactions.csv',
        items_path=Path(data_dir) / 'items.csv',
        users_path=Path(data_dir) / 'users.csv'
    )
    
    # Load models
    import pickle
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
    
    # Create visualizer and report
    visualizer = RecommendationVisualizer(output_dir)
    visualizer.create_comprehensive_report(results_df, dataset, models)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Create visualization report')
    parser.add_argument('--results', type=str, required=True, help='Results CSV file')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--models_dir', type=str, default='models', help='Models directory')
    parser.add_argument('--output_dir', type=str, default='assets/plots', help='Output directory')
    
    args = parser.parse_args()
    
    create_visualization_report(
        args.results,
        args.data_dir,
        args.models_dir,
        args.output_dir
    )
