"""Factorization Machine implementation for recommendation systems."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from ..utils import set_seed

logger = logging.getLogger(__name__)


class FactorizationMachine(BaseEstimator, RegressorMixin):
    """Factorization Machine for recommendation systems.
    
    Factorization Machines model pairwise feature interactions using factorized parameters,
    making them particularly effective for high-dimensional sparse data like recommendation
    systems.
    
    References:
        Rendle, S. (2010). Factorization machines. In ICDM (pp. 995-1000).
    """
    
    def __init__(
        self,
        n_features: int,
        latent_dim: int = 64,
        learning_rate: float = 0.01,
        reg_param: float = 0.01,
        epochs: int = 100,
        batch_size: int = 1024,
        early_stopping_patience: int = 10,
        random_state: Optional[int] = None
    ):
        """Initialize Factorization Machine.
        
        Args:
            n_features: Number of input features.
            latent_dim: Dimension of latent factors.
            learning_rate: Learning rate for SGD.
            reg_param: Regularization parameter.
            epochs: Number of training epochs.
            batch_size: Batch size for training.
            early_stopping_patience: Patience for early stopping.
            random_state: Random seed for reproducibility.
        """
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.reg_param = reg_param
        self.epochs = epochs
        self.batch_size = batch_size
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state
        
        # Initialize parameters
        self._initialize_parameters()
        
        logger.info(f"Factorization Machine initialized: {n_features} features, "
                   f"{latent_dim} latent dimensions")
    
    def _initialize_parameters(self) -> None:
        """Initialize model parameters."""
        if self.random_state is not None:
            set_seed(self.random_state)
        
        # Global bias
        self.w0 = 0.0
        
        # Linear weights (1st order)
        self.w = np.random.normal(0, 0.01, self.n_features)
        
        # Interaction weights (2nd order) - factorized
        self.V = np.random.normal(0, 0.01, (self.n_features, self.latent_dim))
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def _create_feature_vector(self, user_id: int, item_id: int) -> np.ndarray:
        """Create feature vector for user-item pair.
        
        Args:
            user_id: User ID.
            item_id: Item ID.
            
        Returns:
            Binary feature vector.
        """
        features = np.zeros(self.n_features)
        
        # One-hot encoding for user
        if user_id < self.n_features:
            features[user_id] = 1.0
        
        # One-hot encoding for item (offset by number of users)
        item_offset = self.n_features // 2  # Assuming equal user/item features
        if item_id < item_offset:
            features[item_offset + item_id] = 1.0
        
        return features
    
    def _predict_single(self, features: np.ndarray) -> float:
        """Predict rating for a single feature vector.
        
        Args:
            features: Feature vector.
            
        Returns:
            Predicted rating.
        """
        # Global bias
        prediction = self.w0
        
        # Linear terms (1st order)
        prediction += np.dot(self.w, features)
        
        # Interaction terms (2nd order)
        # Sum of squares of factorized interactions
        interaction_sum = 0.0
        for f in range(self.latent_dim):
            sum_square = 0.0
            sum_features = 0.0
            
            for i in range(self.n_features):
                if features[i] != 0:
                    vif = self.V[i, f]
                    sum_features += vif * features[i]
                    sum_square += vif * vif * features[i] * features[i]
            
            interaction_sum += (sum_features * sum_features - sum_square)
        
        prediction += 0.5 * interaction_sum
        
        return prediction
    
    def predict(self, X: Union[List[Tuple[int, int]], np.ndarray]) -> np.ndarray:
        """Predict ratings for user-item pairs.
        
        Args:
            X: List of (user_id, item_id) tuples or feature matrix.
            
        Returns:
            Array of predicted ratings.
        """
        if isinstance(X, list):
            # Convert user-item pairs to feature vectors
            feature_matrix = np.array([
                self._create_feature_vector(user_id, item_id)
                for user_id, item_id in X
            ])
        else:
            feature_matrix = X
        
        predictions = np.array([
            self._predict_single(features)
            for features in feature_matrix
        ])
        
        return predictions
    
    def fit(
        self,
        X: Union[List[Tuple[int, int]], np.ndarray],
        y: Union[List[float], np.ndarray],
        X_val: Optional[Union[List[Tuple[int, int]], np.ndarray]] = None,
        y_val: Optional[Union[List[float], np.ndarray]] = None
    ) -> "FactorizationMachine":
        """Train the Factorization Machine.
        
        Args:
            X: Training features (user-item pairs or feature matrix).
            y: Training targets (ratings).
            X_val: Validation features (optional).
            y_val: Validation targets (optional).
            
        Returns:
            Self.
        """
        if isinstance(X, list):
            # Convert to feature matrix
            X_matrix = np.array([
                self._create_feature_vector(user_id, item_id)
                for user_id, item_id in X
            ])
        else:
            X_matrix = X
        
        y_array = np.array(y)
        
        # Convert validation data if provided
        if X_val is not None and y_val is not None:
            if isinstance(X_val, list):
                X_val_matrix = np.array([
                    self._create_feature_vector(user_id, item_id)
                    for user_id, item_id in X_val
                ])
            else:
                X_val_matrix = X_val
            y_val_array = np.array(y_val)
        else:
            X_val_matrix = None
            y_val_array = None
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Shuffle data
            indices = np.random.permutation(len(X_matrix))
            X_shuffled = X_matrix[indices]
            y_shuffled = y_array[indices]
            
            epoch_loss = 0.0
            
            # Mini-batch training
            for i in range(0, len(X_shuffled), self.batch_size):
                batch_X = X_shuffled[i:i + self.batch_size]
                batch_y = y_shuffled[i:i + self.batch_size]
                
                batch_loss = self._train_batch(batch_X, batch_y)
                epoch_loss += batch_loss
            
            avg_loss = epoch_loss / (len(X_shuffled) // self.batch_size + 1)
            self.train_losses.append(avg_loss)
            
            # Validation
            if X_val_matrix is not None:
                val_predictions = self.predict(X_val_matrix)
                val_loss = np.mean((y_val_array - val_predictions) ** 2)
                self.val_losses.append(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
                if patience_counter >= self.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
                
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, "
                               f"Val Loss = {val_loss:.4f}")
            else:
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}")
        
        return self
    
    def _train_batch(self, X_batch: np.ndarray, y_batch: np.ndarray) -> float:
        """Train on a single batch.
        
        Args:
            X_batch: Batch of feature vectors.
            y_batch: Batch of target values.
            
        Returns:
            Batch loss.
        """
        batch_loss = 0.0
        
        for i, (features, target) in enumerate(zip(X_batch, y_batch)):
            prediction = self._predict_single(features)
            error = target - prediction
            
            batch_loss += error ** 2
            
            # Update parameters using SGD
            self._update_parameters(features, error)
        
        return batch_loss / len(X_batch)
    
    def _update_parameters(self, features: np.ndarray, error: float) -> None:
        """Update model parameters using SGD.
        
        Args:
            features: Feature vector.
            error: Prediction error.
        """
        # Update global bias
        self.w0 += self.learning_rate * error
        
        # Update linear weights
        for i in range(self.n_features):
            if features[i] != 0:
                self.w[i] += self.learning_rate * (error * features[i] - 
                                                  self.reg_param * self.w[i])
        
        # Update interaction weights
        for i in range(self.n_features):
            if features[i] != 0:
                for f in range(self.latent_dim):
                    # Calculate gradient for V[i, f]
                    gradient = 0.0
                    for j in range(self.n_features):
                        if j != i and features[j] != 0:
                            gradient += self.V[j, f] * features[j]
                    
                    gradient *= features[i] * error
                    
                    # Update with regularization
                    self.V[i, f] += self.learning_rate * (gradient - 
                                                         self.reg_param * self.V[i, f])
    
    def get_feature_importance(self, user_id: int, item_id: int) -> Dict[str, float]:
        """Get feature importance for a prediction.
        
        Args:
            user_id: User ID.
            item_id: Item ID.
            
        Returns:
            Dictionary of feature contributions.
        """
        features = self._create_feature_vector(user_id, item_id)
        
        # Global bias contribution
        contributions = {'global_bias': self.w0}
        
        # Linear contributions
        for i in range(self.n_features):
            if features[i] != 0:
                contributions[f'linear_{i}'] = self.w[i] * features[i]
        
        # Interaction contributions
        interaction_sum = 0.0
        for f in range(self.latent_dim):
            sum_square = 0.0
            sum_features = 0.0
            
            for i in range(self.n_features):
                if features[i] != 0:
                    vif = self.V[i, f]
                    sum_features += vif * features[i]
                    sum_square += vif * vif * features[i] * features[i]
            
            interaction_sum += (sum_features * sum_features - sum_square)
        
        contributions['interactions'] = 0.5 * interaction_sum
        
        return contributions
    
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
            List of (item_id, score) tuples sorted by score.
        """
        if candidate_items is None:
            # Use all items as candidates
            candidate_items = list(range(self.n_features // 2))  # Assuming equal user/item features
        
        # Get predictions for all candidate items
        predictions = []
        for item_id in candidate_items:
            score = self.predict([(user_id, item_id)])[0]
            predictions.append((item_id, score))
        
        # Sort by score and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
    
    def get_similar_items(
        self,
        item_id: int,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Get items similar to a given item based on learned embeddings.
        
        Args:
            item_id: Item ID.
            top_k: Number of similar items.
            
        Returns:
            List of (item_id, similarity) tuples.
        """
        # Get item embedding (assuming items start at offset)
        item_offset = self.n_features // 2
        if item_id >= item_offset:
            return []
        
        item_embedding_idx = item_offset + item_id
        item_embedding = self.V[item_embedding_idx]
        
        # Calculate similarities with all other items
        similarities = []
        for other_item_id in range(item_offset):
            if other_item_id != item_id:
                other_embedding_idx = item_offset + other_item_id
                other_embedding = self.V[other_embedding_idx]
                
                # Cosine similarity
                similarity = np.dot(item_embedding, other_embedding) / (
                    np.linalg.norm(item_embedding) * np.linalg.norm(other_embedding)
                )
                similarities.append((other_item_id, similarity))
        
        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
