"""Classification dataset generation for hyperparameter examples."""

import numpy as np
import torch
from sklearn.datasets import make_moons, make_blobs
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class ClassificationDataGenerator:
    """Generate 2D classification datasets for hyperparameter tuning examples."""
    
    def __init__(self, random_seed: Optional[int] = None):
        """Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(random_seed)
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def generate_moons_data(
        self,
        n_samples: int = 500,
        noise: float = 0.25,
        test_size: float = 0.8,
        random_state: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate a moons dataset split into train/validation.
        
        The moons dataset creates two interleaving half circles, useful for
        demonstrating non-linear decision boundaries.
        
        Args:
            n_samples: Total number of samples
            noise: Standard deviation of Gaussian noise added to the data
            test_size: Fraction of data to use for validation
            random_state: Random seed for sklearn
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val) as torch tensors
        """
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state or 0)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return (
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32)
        )
    
    def generate_blobs_data(
        self,
        n_samples: int = 800,
        centers: list = None,
        cluster_std: float = 0.5,
        extra_noise: float = 0.2,
        test_size: float = 0.8,
        random_state: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate a blobs dataset with custom labeling.
        
        Creates multiple clusters and maps them to binary labels in an
        alternating pattern. Useful for attention head examples.
        
        Args:
            n_samples: Total number of samples
            centers: List of (x, y) center coordinates
            cluster_std: Standard deviation of each cluster
            extra_noise: Additional noise to add after generation
            test_size: Fraction of data to use for validation
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val) as torch tensors
        """
        if centers is None:
            centers = [(-2, 0), (0, 2), (2, 0), (0, -2)]
        
        X_all, y_raw = make_blobs(
            n_samples=n_samples,
            centers=centers,
            cluster_std=cluster_std,
            random_state=random_state or 0
        )
        
        # Map cluster IDs to binary labels in alternating pattern
        label_map = np.array([0, 1, 0, 1])
        y_all = label_map[y_raw]
        
        # Add extra noise
        X_all += extra_noise * self.rng.standard_normal(X_all.shape)
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
        )
        
        return (
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32)
        )

