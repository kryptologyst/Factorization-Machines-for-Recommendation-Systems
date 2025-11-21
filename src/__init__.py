"""Factorization Machines Recommendation System Package."""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

from .data import RecommendationDataset, generate_synthetic_dataset
from .models.factorization_machine import FactorizationMachine
from .models.baseline_models import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from .evaluation import evaluate_model, RecommendationMetrics
from .experiments import ExperimentRunner
from .visualization import RecommendationVisualizer
from .utils import set_seed, load_config, save_config

__all__ = [
    'RecommendationDataset',
    'generate_synthetic_dataset',
    'FactorizationMachine',
    'PopularityRecommender',
    'UserKNNRecommender',
    'ItemKNNRecommender',
    'evaluate_model',
    'RecommendationMetrics',
    'ExperimentRunner',
    'RecommendationVisualizer',
    'set_seed',
    'load_config',
    'save_config'
]
